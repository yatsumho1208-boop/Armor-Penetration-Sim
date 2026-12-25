"""
APS Terminal Ballistics Lab V8.0 - 3D VTK & Telemetry Data Logger
=============================================================================
High-speed vectorized VTK 3.0 ASCII PolyData particle exporter and telemetry
recorder for 3D hypervelocity terminal ballistics simulations.
"""

import os
import csv
import json
import queue
import threading
import zipfile
import numpy as np

from version import APP_VERSION

__version__ = APP_VERSION
__module_version__ = "9.2.0"



class DataLogger3D:
    """Records and exports 3D particle state snapshots with async fast-zlib .npz streaming."""
    def __init__(self, log_dir="logs"):
        self.log_dir = log_dir
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)
        self.log_file = os.path.join(log_dir, "simulation_results.csv")
        self._async_q = None
        self._async_thread = None
        self._static_meta_sig = None  # (n_pts, mat_hash, proj_hash) written to static_meta.npz

    def _ensure_async_worker(self):
        if self._async_thread is None or not self._async_thread.is_alive():
            self._async_q = queue.Queue(maxsize=2)

            def _writer_loop():
                while True:
                    job = self._async_q.get()
                    if job is None:
                        self._async_q.task_done()
                        break
                    try:
                        args, kwargs = job
                        if len(args) == 3 and args[0] == "_prequantized":
                            self._write_quantized_npz(args[1], args[2])
                        else:
                            self.export_frame(*args, **kwargs)
                    except Exception as e:
                        print(f"[LOGGER WARN] Async frame write failed: {e}")
                    finally:
                        self._async_q.task_done()

            self._async_thread = threading.Thread(target=_writer_loop, daemon=True)
            self._async_thread.start()

    def _quantize_payload(self, positions, velocities, damage, mat_id,
                          pressure=None, stress=None, temp=None, is_proj=None):
        """V9.2.0 Pre-quantize + dead-zone zeroing (~3x smaller RAM copy & ~2x smaller disk frames)."""
        pos = np.asarray(positions, dtype=np.float32)
        num_points = len(pos)
        if num_points == 0:
            return None
        vel = np.asarray(velocities, dtype=np.float32)
        dmg = np.asarray(damage, dtype=np.float32)
        m_id = np.asarray(mat_id, dtype=np.int32)

        pts_3d = pos if pos.shape[1] == 3 else np.pad(pos, ((0, 0), (0, 3 - pos.shape[1])))
        vel_3d = vel if vel.shape[1] == 3 else np.pad(vel, ((0, 0), (0, 3 - vel.shape[1])))

        pmin = pts_3d.min(axis=0).astype(np.float32)
        pmax = pts_3d.max(axis=0).astype(np.float32)
        pscale = np.maximum(1e-6, pmax - pmin)
        pos_u16 = np.clip(np.rint((pts_3d - pmin) / pscale * 65535.0), 0.0, 65535.0).astype(np.uint16)
        # V9.2.0 Lossless uint16 modular delta + byte-shuffle (~2.4x smaller pos with 0 extra error!)
        pos_d = np.empty_like(pos_u16)
        pos_d[0] = pos_u16[0]
        if num_points > 1:
            pos_d[1:] = pos_u16[1:] - pos_u16[:-1]
        pos_dshuf = np.ascontiguousarray(
            np.ascontiguousarray(pos_d.T).view(np.uint8).reshape(3, num_points, 2).transpose(0, 2, 1)
        )

        # Dead-zone noise zeroing + lossless byte-shuffle on float16 velocity (~2x smaller!)
        vel_q = np.where(np.abs(vel_3d) < 1.0, 0.0, vel_3d)
        vel_f16 = np.clip(vel_q, -60000.0, 60000.0).astype(np.float16)
        vel_shuf = np.ascontiguousarray(
            np.ascontiguousarray(vel_f16.T).view(np.uint8).reshape(3, num_points, 2).transpose(0, 2, 1)
        )

        dmg_u8 = np.clip(np.rint(dmg * 255.0), 0.0, 255.0).astype(np.uint8)
        mat_i8 = np.clip(m_id, -128, 127).astype(np.int8)

        # Signed sqrt-mapped int8 pressure (~5.7x smaller, covers +/-161 GPa with ~0.04 GPa near 0)
        if pressure is not None:
            p_gpa = np.asarray(pressure, dtype=np.float32) * 1e-9
            p_gpa = np.where(np.abs(p_gpa) < 0.015, 0.0, p_gpa)
            p_sqi8 = np.clip(np.rint(np.sign(p_gpa) * np.sqrt(np.abs(p_gpa)) * 10.0), -127, 127).astype(np.int8)
        else:
            p_sqi8 = np.zeros(num_points, dtype=np.int8)

        # Sqrt-mapped uint8 Von Mises stress (~5.8x smaller, covers 0..162 GPa)
        if stress is not None:
            s_gpa = np.asarray(stress, dtype=np.float32) * 1e-9
            s_gpa = np.where(np.abs(s_gpa) < 0.015, 0.0, s_gpa)
            s_squ8 = np.clip(np.rint(np.sqrt(np.maximum(0.0, s_gpa)) * 20.0), 0, 255).astype(np.uint8)
        else:
            s_squ8 = np.zeros(num_points, dtype=np.uint8)

        if temp is not None:
            t_arr = np.asarray(temp, dtype=np.float32)
            t_arr = np.where(np.abs(t_arr - 298.0) < 2.0, 298.0, t_arr)
            t_f16 = np.clip(t_arr, 0.0, 60000.0).astype(np.float16)
        else:
            t_f16 = np.full(num_points, 298.0, dtype=np.float16)
        temp_shuf = np.ascontiguousarray(np.ascontiguousarray(t_f16).view(np.uint8).reshape(num_points, 2).T)

        proj_i8 = np.asarray(is_proj, dtype=np.int8).copy() if is_proj is not None else None
        return dict(
            pos_dshuf=pos_dshuf,
            pos_bounds=np.vstack([pmin, pmax]).astype(np.float32),
            vel_shuf=vel_shuf,
            damage_u8=dmg_u8,
            mat_id=mat_i8,
            pressure_sqi8=p_sqi8,
            stress_squ8=s_squ8,
            temp_shuf=temp_shuf,
            is_proj=proj_i8,
        )

    def _write_quantized_npz(self, payload: dict, filename: str, compresslevel: int = 3):
        if not filename.endswith(".npz") and not filename.endswith(".v8z"):
            filename = os.path.splitext(filename)[0] + ".npz"
        path = os.path.join(self.log_dir, filename)
        if payload is None:
            return path

        mat_i8 = payload["mat_id"]
        proj_i8 = payload["is_proj"]
        n_pts = len(mat_i8)
        # Fast deterministic signature for static_meta.npz deduplication
        sig = (
            n_pts,
            int(mat_i8.sum(dtype=np.int64)),
            int(mat_i8[::max(1, n_pts // 1024)].tobytes().__hash__()) if n_pts > 0 else 0,
            int(proj_i8.sum(dtype=np.int64)) if proj_i8 is not None else -1,
        )
        meta_path = os.path.join(self.log_dir, "static_meta.npz")
        omit_static = False
        if self._static_meta_sig is None and not os.path.exists(meta_path):
            # Write static_meta.npz once for this run
            meta_kw = {"mat_id": mat_i8}
            if proj_i8 is not None:
                meta_kw["is_proj"] = proj_i8
            with zipfile.ZipFile(meta_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
                for k, arr in meta_kw.items():
                    with zf.open(f"{k}.npy", mode="w", force_zip64=True) as f_entry:
                        np.lib.format.write_array(f_entry, np.ascontiguousarray(arr), allow_pickle=False)
            self._static_meta_sig = sig
            omit_static = True
        elif self._static_meta_sig == sig and os.path.exists(meta_path):
            omit_static = True

        save_kwargs = dict(
            pos_dshuf=payload["pos_dshuf"],
            pos_bounds=payload["pos_bounds"],
            vel_shuf=payload["vel_shuf"],
            damage_u8=payload["damage_u8"],
            pressure_sqi8=payload["pressure_sqi8"],
            stress_squ8=payload["stress_squ8"],
            temp_shuf=payload["temp_shuf"],
        )
        if not omit_static:
            save_kwargs["mat_id"] = mat_i8
            if proj_i8 is not None:
                save_kwargs["is_proj"] = proj_i8

        with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=compresslevel) as zf:
            for k, arr in save_kwargs.items():
                with zf.open(f"{k}.npy", mode="w", force_zip64=True) as f_entry:
                    np.lib.format.write_array(f_entry, np.ascontiguousarray(arr), allow_pickle=False)
        return path

    def export_frame_async(self, positions, velocities, damage, mat_id, filename,
                           pressure=None, stress=None, temp=None, is_proj=None, fmt="compressed"):
        """Queues a lean pre-quantized snapshot for non-blocking background disk compression & write."""
        self._ensure_async_worker()
        if fmt == "compressed" or filename.endswith(".npz") or filename.endswith(".v8z"):
            payload = self._quantize_payload(positions, velocities, damage, mat_id,
                                             pressure=pressure, stress=stress, temp=temp, is_proj=is_proj)
            self._async_q.put((("_prequantized", payload, filename), {}))
            return
        args = (
            np.array(positions, dtype=np.float32, copy=True),
            np.array(velocities, dtype=np.float32, copy=True),
            np.array(damage, dtype=np.float32, copy=True),
            np.array(mat_id, dtype=np.int32, copy=True),
            filename,
        )
        kwargs = dict(
            pressure=np.array(pressure, dtype=np.float32, copy=True) if pressure is not None else None,
            stress=np.array(stress, dtype=np.float32, copy=True) if stress is not None else None,
            temp=np.array(temp, dtype=np.float32, copy=True) if temp is not None else None,
            is_proj=np.array(is_proj, dtype=np.int8, copy=True) if is_proj is not None else None,
            fmt=fmt,
        )
        self._async_q.put((args, kwargs))

    def flush(self):
        """Waits for all queued async frame writes to finish cleanly."""
        if self._async_q is not None:
            self._async_q.join()
            self._async_q.put(None)
            if self._async_thread is not None:
                self._async_thread.join(timeout=10.0)
            self._async_q = None
            self._async_thread = None

    def log_impact_stats(self, stats):
        """Appends impact telemetry and penetrator stats to CSV log."""
        file_exists = os.path.isfile(self.log_file)
        with open(self.log_file, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=stats.keys())
            if not file_exists:
                writer.writeheader()
            writer.writerow(stats)

    def export_json(self, data, filename):
        """Serializes dictionary data to JSON."""
        path = os.path.join(self.log_dir, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=4)

    def export_compressed(self, positions, velocities, damage, mat_id, filename,
                          pressure=None, stress=None, temp=None, is_proj=None):
        """
        V9.2.0 Ultra-compact compressed binary archive exporter (.npz / .v8z).
        Uses static_meta.npz deduplication, dead-zone noise zeroing, and uint16/float16 encoding.
        """
        payload = self._quantize_payload(positions, velocities, damage, mat_id,
                                         pressure=pressure, stress=stress, temp=temp, is_proj=is_proj)
        return self._write_quantized_npz(payload, filename)

    def export_frame(self, positions, velocities, damage, mat_id, filename,
                     pressure=None, stress=None, temp=None, is_proj=None, fmt="compressed"):
        """
        Universal frame exporter supporting ultra-compressed binary (.npz),
        compressed VTK (.vtk.gz), or legacy ASCII VTK (.vtk).
        """
        if fmt == "compressed" or filename.endswith(".npz") or filename.endswith(".v8z"):
            return self.export_compressed(positions, velocities, damage, mat_id, filename,
                                          pressure=pressure, stress=stress, temp=temp, is_proj=is_proj)
        elif fmt == "vtk_gz" or filename.endswith(".vtk.gz"):
            import gzip
            if not filename.endswith(".vtk.gz"):
                filename = os.path.splitext(filename)[0] + ".vtk.gz"
            path = os.path.join(self.log_dir, filename)
            num_points = len(positions)
            if num_points == 0:
                return path

            pos = np.asarray(positions, dtype=np.float32)
            vel = np.asarray(velocities, dtype=np.float32)
            dmg = np.asarray(damage, dtype=np.float32)
            m_id = np.asarray(mat_id, dtype=np.int32)
            pts_3d = pos if pos.shape[1] == 3 else np.pad(pos, ((0, 0), (0, 3 - pos.shape[1])))
            vel_3d = vel if vel.shape[1] == 3 else np.pad(vel, ((0, 0), (0, 3 - vel.shape[1])))

            with gzip.open(path, "wt", encoding="ascii") as f:
                f.write("# vtk DataFile Version 3.0\nAPS 3D MPM Hydrocode\nASCII\nDATASET POLYDATA\n")
                f.write(f"POINTS {num_points} float\n")
                np.savetxt(f, pts_3d, fmt="%.6g")
                f.write(f"POINT_DATA {num_points}\nSCALARS damage float 1\nLOOKUP_TABLE default\n")
                np.savetxt(f, dmg, fmt="%.4g")
                f.write("SCALARS mat_id int 1\nLOOKUP_TABLE default\n")
                np.savetxt(f, m_id, fmt="%d")
                if pressure is not None:
                    f.write("SCALARS pressure float 1\nLOOKUP_TABLE default\n")
                    np.savetxt(f, np.asarray(pressure, dtype=np.float32), fmt="%.6g")
                if stress is not None:
                    f.write("SCALARS stress_eff float 1\nLOOKUP_TABLE default\n")
                    np.savetxt(f, np.asarray(stress, dtype=np.float32), fmt="%.6g")
                if temp is not None:
                    f.write("SCALARS temperature float 1\nLOOKUP_TABLE default\n")
                    np.savetxt(f, np.asarray(temp, dtype=np.float32), fmt="%.6g")
                f.write("VECTORS velocity float\n")
                np.savetxt(f, vel_3d, fmt="%.6g")
            return path
        else:
            return self.export_vtk(positions, velocities, damage, mat_id, filename,
                                   pressure=pressure, stress=stress, temp=temp)

    def export_vtk(self, positions, velocities, damage, mat_id, filename,
                   pressure=None, stress=None, temp=None):
        """Vectorized VTK 3.0 ASCII PolyData particle exporter for full 3D coordinates."""
        path = os.path.join(self.log_dir, filename)
        num_points = len(positions)
        if num_points == 0:
            return

        pos = np.asarray(positions, dtype=np.float32)
        vel = np.asarray(velocities, dtype=np.float32)
        dmg = np.asarray(damage, dtype=np.float32)
        m_id = np.asarray(mat_id, dtype=np.int32)

        # Ensure positions are 3D
        if pos.shape[1] == 2:
            pts_3d = np.zeros((num_points, 3), dtype=np.float32)
            pts_3d[:, :2] = pos
        else:
            pts_3d = pos[:, :3]

        # Ensure velocities are 3D
        if vel.shape[1] == 2:
            vel_3d = np.zeros((num_points, 3), dtype=np.float32)
            vel_3d[:, :2] = vel
        else:
            vel_3d = vel[:, :3]

        with open(path, "w", encoding="ascii") as f:
            f.write("# vtk DataFile Version 3.0\n")
            f.write("APS 3D MPM Particle Hydrocode State\n")
            f.write("ASCII\n")
            f.write("DATASET POLYDATA\n")
            f.write(f"POINTS {num_points} float\n")
            np.savetxt(f, pts_3d, fmt="%.6g")

            f.write(f"POINT_DATA {num_points}\n")

            # Fracture Damage scalar field
            f.write("SCALARS damage float 1\n")
            f.write("LOOKUP_TABLE default\n")
            np.savetxt(f, dmg, fmt="%.4g")

            # Material ID scalar field
            f.write("SCALARS mat_id int 1\n")
            f.write("LOOKUP_TABLE default\n")
            np.savetxt(f, m_id, fmt="%d")

            # Pressure field
            if pressure is not None:
                f.write("SCALARS pressure float 1\n")
                f.write("LOOKUP_TABLE default\n")
                np.savetxt(f, np.asarray(pressure, dtype=np.float32), fmt="%.6g")

            # Effective Von Mises stress field
            if stress is not None:
                f.write("SCALARS stress_eff float 1\n")
                f.write("LOOKUP_TABLE default\n")
                np.savetxt(f, np.asarray(stress, dtype=np.float32), fmt="%.6g")

            # Temperature field
            if temp is not None:
                f.write("SCALARS temperature float 1\n")
                f.write("LOOKUP_TABLE default\n")
                np.savetxt(f, np.asarray(temp, dtype=np.float32), fmt="%.6g")

            # 3D Velocity vectors
            f.write("VECTORS velocity float\n")
            np.savetxt(f, vel_3d, fmt="%.6g")
