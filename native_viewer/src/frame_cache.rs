//! Bounded async LRU frame loader & prefetcher tailored for low-RAM / dual-core
//! devices like Surface Pro 5.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crate::npz_loader::{load_frame_npz, load_static_meta, DecodedFrame, NeededFields, StaticMeta};

#[derive(Clone)]
struct CacheRequest {
    generation: u64,
    frame_pos: usize,
    frame_idx: usize,
    path: PathBuf,
    needed: NeededFields,
    meta: Option<Arc<StaticMeta>>,
}

struct SharedState {
    generation: u64,
    queue: VecDeque<CacheRequest>,
    in_flight: HashSet<(u64, usize, u32)>,
    completed: VecDeque<(u64, usize, Result<DecodedFrame, String>)>,
    quit: bool,
}

pub struct AsyncFrameCache {
    shared: Arc<(Mutex<SharedState>, Condvar)>,
    lru: HashMap<usize, DecodedFrame>,
    lru_order: VecDeque<usize>,
    pub total_bytes: usize,
    pub max_bytes: usize,
    pub generation: u64,
    meta: Option<Arc<StaticMeta>>,
    _workers: Vec<thread::JoinHandle<()>>,
}

impl AsyncFrameCache {
    pub fn new(max_mb: usize, num_workers: usize) -> Self {
        let shared = Arc::new((
            Mutex::new(SharedState {
                generation: 0,
                queue: VecDeque::new(),
                in_flight: HashSet::new(),
                completed: VecDeque::new(),
                quit: false,
            }),
            Condvar::new(),
        ));
        let mut workers = Vec::new();
        for _ in 0..num_workers.max(1) {
            let sh = Arc::clone(&shared);
            workers.push(thread::spawn(move || loop {
                let req = {
                    let (lock, cv) = &*sh;
                    let mut st = lock.lock().unwrap();
                    while st.queue.is_empty() && !st.quit {
                        st = cv.wait(st).unwrap();
                    }
                    if st.quit {
                        return;
                    }
                    let r = st.queue.pop_front();
                    if let Some(ref item) = r {
                        st.in_flight.insert((item.generation, item.frame_pos, item.needed.0));
                    }
                    r
                };
                let Some(req) = req else { continue };
                let key = (req.generation, req.frame_pos, req.needed.0);
                let res = load_frame_npz(&req.path, req.frame_idx, req.needed, req.meta.as_ref());
                let (lock, _) = &*sh;
                let mut st = lock.lock().unwrap();
                st.in_flight.remove(&key);
                if req.generation == st.generation {
                    st.completed.push_back((req.generation, req.frame_pos, res));
                }
            }));
        }
        Self {
            shared,
            lru: HashMap::new(),
            lru_order: VecDeque::new(),
            total_bytes: 0,
            max_bytes: max_mb.max(64) * 1024 * 1024,
            generation: 0,
            meta: None,
            _workers: workers,
        }
    }

    pub fn set_run_dir(&mut self, run_dir: &std::path::Path) {
        self.generation += 1;
        self.lru.clear();
        self.lru_order.clear();
        self.total_bytes = 0;
        self.meta = load_static_meta(run_dir).map(Arc::new);
        let (lock, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        st.generation = self.generation;
        st.queue.clear();
        st.in_flight.clear();
        st.completed.clear();
    }

    pub fn set_max_mb(&mut self, max_mb: usize) {
        self.max_bytes = max_mb.max(64) * 1024 * 1024;
        self.evict_if_needed(None);
    }

    pub fn get(&mut self, frame_pos: usize, needed: NeededFields) -> Option<&DecodedFrame> {
        let ok = self
            .lru
            .get(&frame_pos)
            .map(|f| (f.fields.0 & needed.0) == needed.0)
            .unwrap_or(false);
        if ok {
            self.lru_order.retain(|&x| x != frame_pos);
            self.lru_order.push_back(frame_pos);
            return self.lru.get(&frame_pos);
        }
        None
    }

    pub fn is_cached(&self, frame_pos: usize) -> bool {
        self.lru.contains_key(&frame_pos)
    }

    pub fn cached_count(&self) -> usize {
        self.lru.len()
    }

    pub fn avg_frame_bytes(&self) -> Option<usize> {
        if self.lru.is_empty() {
            None
        } else {
            Some((self.total_bytes / self.lru.len()).max(1))
        }
    }

    pub fn pending_count(&self) -> usize {
        let (lock, _) = &*self.shared;
        let st = lock.lock().unwrap();
        st.queue.len() + st.in_flight.len()
    }

    pub fn clear_queue(&self) {
        let (lock, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        st.queue.clear();
    }

    pub fn prune_queue_except(&self, keep_positions: &[usize]) {
        let (lock, _) = &*self.shared;
        let mut st = lock.lock().unwrap();
        let gen = self.generation;
        st.queue
            .retain(|r| r.generation == gen && keep_positions.contains(&r.frame_pos));
    }

    pub fn request(&self, frame_pos: usize, frame_idx: usize, path: PathBuf, needed: NeededFields, high_priority: bool) {
        if let Some(f) = self.lru.get(&frame_pos) {
            if (f.fields.0 & needed.0) == needed.0 {
                return;
            }
        }
        let key = (self.generation, frame_pos, needed.0);
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap();
        if st.in_flight.contains(&key) {
            return;
        }
        if let Some(idx) = st
            .queue
            .iter()
            .position(|r| r.generation == self.generation && r.frame_pos == frame_pos && r.needed == needed)
        {
            if high_priority {
                if let Some(existing) = st.queue.remove(idx) {
                    st.queue.push_front(existing);
                }
            }
            return;
        }
        let req = CacheRequest {
            generation: self.generation,
            frame_pos,
            frame_idx,
            path,
            needed,
            meta: self.meta.clone(),
        };
        if high_priority {
            st.queue.push_front(req);
        } else {
            st.queue.push_back(req);
        }
        cv.notify_one();
    }

    /// Drains newly completed frames into the LRU cache; returns true if any arrived.
    pub fn poll_completed(&mut self, keep_pos: usize) -> Vec<(usize, Result<(), String>)> {
        let items: Vec<_> = {
            let (lock, _) = &*self.shared;
            let mut st = lock.lock().unwrap();
            st.completed.drain(..).collect()
        };
        let mut out = Vec::new();
        for (gen, frame_pos, res) in items {
            if gen != self.generation {
                continue;
            }
            match res {
                Ok(frame) => {
                    let sz = frame.approx_bytes();
                    if let Some(old) = self.lru.insert(frame_pos, frame) {
                        self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes());
                    }
                    self.total_bytes += sz;
                    self.lru_order.retain(|&x| x != frame_pos);
                    self.lru_order.push_back(frame_pos);
                    self.evict_if_needed(Some(keep_pos));
                    out.push((frame_pos, Ok(())));
                }
                Err(e) => {
                    out.push((frame_pos, Err(e)));
                }
            }
        }
        out
    }

    fn evict_if_needed(&mut self, keep_pos: Option<usize>) {
        while self.total_bytes > self.max_bytes && self.lru.len() > 1 {
            let Some(front) = self.lru_order.pop_front() else { break };
            if Some(front) == keep_pos {
                self.lru_order.push_back(front);
                if self.lru_order.len() <= 1 {
                    break;
                }
                continue;
            }
            if let Some(old) = self.lru.remove(&front) {
                self.total_bytes = self.total_bytes.saturating_sub(old.approx_bytes());
            }
        }
    }
}

impl Drop for AsyncFrameCache {
    fn drop(&mut self) {
        let (lock, cv) = &*self.shared;
        let mut st = lock.lock().unwrap();
        st.quit = true;
        cv.notify_all();
    }
}
