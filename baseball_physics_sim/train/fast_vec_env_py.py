"""Zero-copy Python ctypes wrapper for runtime_cpp/fast_vec_env.dll."""

from __future__ import annotations

import ctypes
from pathlib import Path
import mujoco
import numpy as np

from models.model_builder import build_player_mjcf, load_player_specs


OBS_DIM = 115
PRIV_DIM = 24
ACT_DIM = 39


class RolloutWeightsC(ctypes.Structure):
    _fields_ = [
        ("h1", ctypes.c_int),
        ("h2", ctypes.c_int),
        ("obs_mean", ctypes.POINTER(ctypes.c_float)),
        ("obs_inv_std", ctypes.POINTER(ctypes.c_float)),
        ("aw0", ctypes.POINTER(ctypes.c_float)),
        ("ab0", ctypes.POINTER(ctypes.c_float)),
        ("aw1", ctypes.POINTER(ctypes.c_float)),
        ("ab1", ctypes.POINTER(ctypes.c_float)),
        ("aw2", ctypes.POINTER(ctypes.c_float)),
        ("ab2", ctypes.POINTER(ctypes.c_float)),
        ("log_std", ctypes.POINTER(ctypes.c_float)),
    ]


class FastCppVecEnv:
    def __init__(
        self,
        num_envs: int = 64,
        num_threads: int = 16,
        max_steps: int = 500,
        task_mode: int = 0,
        seed: int = 42,
        players_csv: Path | None = None,
        dll_path: Path | None = None,
    ) -> None:
        project_root = Path(__file__).resolve().parent.parent
        if players_csv is None:
            players_csv = project_root / "data" / "synthetic_players_1000.csv"
        if dll_path is None:
            dll_path = project_root / "runtime_cpp" / "fast_vec_env.dll"

        self.num_envs = num_envs
        self.obs_dim = OBS_DIM
        self.act_dim = ACT_DIM

        # Load DLL and define C signatures
        self._lib = ctypes.CDLL(str(dll_path))
        c_f_ptr = ctypes.POINTER(ctypes.c_float)
        c_u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        c_str_ptr = ctypes.POINTER(ctypes.c_char_p)

        self._lib.fve_create.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int,
            c_str_ptr, c_f_ptr, c_f_ptr, ctypes.c_int, ctypes.c_int, ctypes.c_uint32,
        ]
        self._lib.fve_create.restype = ctypes.c_void_p

        self._lib.fve_reset_all.argtypes = [ctypes.c_void_p, c_f_ptr]
        self._lib.fve_reset_all.restype = None

        self._lib.fve_step_batch.argtypes = [
            ctypes.c_void_p, c_f_ptr, c_f_ptr, c_f_ptr, c_u8_ptr, c_f_ptr,
        ]
        self._lib.fve_step_batch.restype = None

        self._lib.fve_collect_rollout.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(RolloutWeightsC),
            ctypes.c_int,
            c_f_ptr, c_f_ptr, c_f_ptr,
            c_f_ptr, c_f_ptr,
            c_f_ptr, c_u8_ptr,
            c_f_ptr, c_f_ptr, c_f_ptr,
        ]
        self._lib.fve_collect_rollout.restype = None

        self._lib.fve_destroy.argtypes = [ctypes.c_void_p]
        self._lib.fve_destroy.restype = None

        # Sample num_envs diverse fielders and cache their customized MJCF XML files
        all_specs = [s for s in load_player_specs(players_csv) if s.role != "umpire"]
        rng = np.random.default_rng(seed)
        chosen = rng.choice(len(all_specs), size=num_envs, replace=num_envs > len(all_specs))

        cache_dir = project_root / "train" / "cache_xml"
        cache_dir.mkdir(parents=True, exist_ok=True)

        xml_paths_bytes: list[bytes] = []
        spec_feats = np.zeros((num_envs, 16), dtype=np.float32)
        player_params = np.zeros((num_envs, 11), dtype=np.float32)

        with_bat = (task_mode == 5)
        for i, idx in enumerate(chosen):
            s = all_specs[int(idx)]
            suffix = "_bat" if with_bat else ""
            xml_file = cache_dir / f"player_{s.player_id}{suffix}.xml"
            if not xml_file.exists():
                xml_file.write_text(build_player_mjcf(s, with_bat=with_bat), encoding="utf-8")
            xml_paths_bytes.append(str(xml_file).encode("utf-8"))
            spec_feats[i] = np.asarray(s.to_feature_vector(), dtype=np.float32)
            player_params[i] = np.asarray(
                [
                    s.height_m,
                    s.weight_kg,
                    s.leg_length_ratio,
                    s.arm_strength,
                    s.grip_strength,
                    s.reaction_delay_ms,
                    s.fatigue_rate,
                    s.fatigue_recovery_rate,
                    s.stamina_capacity,
                    s.fatigue_torque_drop,
                    s.fatigue_delay_increase_ms,
                ],
                dtype=np.float32,
            )

        c_paths = (ctypes.c_char_p * num_envs)(*xml_paths_bytes)
        mujoco_dll = Path(mujoco.__file__).resolve().parent / "mujoco.dll"

        self._handle = self._lib.fve_create(
            str(mujoco_dll).encode("utf-8"),
            num_envs,
            num_threads,
            c_paths,
            spec_feats.ctypes.data_as(c_f_ptr),
            player_params.ctypes.data_as(c_f_ptr),
            max_steps,
            task_mode,
            seed,
        )
        if not self._handle:
            raise RuntimeError(f"fve_create failed (mujoco_dll={mujoco_dll})")

        # Pre-allocated contiguous NumPy buffers for zero-copy stepping
        self.obs_buf = np.zeros((num_envs, OBS_DIM), dtype=np.float32)
        self.rew_buf = np.zeros((num_envs,), dtype=np.float32)
        self.done_buf = np.zeros((num_envs,), dtype=np.uint8)
        self.info_buf = np.zeros((num_envs, 4), dtype=np.float32)

        self._obs_ptr = self.obs_buf.ctypes.data_as(c_f_ptr)
        self._rew_ptr = self.rew_buf.ctypes.data_as(c_f_ptr)
        self._done_ptr = self.done_buf.ctypes.data_as(c_u8_ptr)
        self._info_ptr = self.info_buf.ctypes.data_as(c_f_ptr)

    def reset(self) -> np.ndarray:
        self._lib.fve_reset_all(self._handle, self._obs_ptr)
        return self.obs_buf

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        act_c = np.ascontiguousarray(actions, dtype=np.float32)
        self._lib.fve_step_batch(
            self._handle,
            act_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._obs_ptr,
            self._rew_ptr,
            self._done_ptr,
            self._info_ptr,
        )
        return self.obs_buf, self.rew_buf, self.done_buf, self.info_buf

    def collect_rollout(
        self,
        weights_dict: dict[str, np.ndarray],
        rollout_steps: int,
        raw_obs_out: np.ndarray,
        norm_obs_out: np.ndarray,
        priv_obs_out: np.ndarray,
        act_out: np.ndarray,
        logp_out: np.ndarray,
        rew_out: np.ndarray,
        done_out: np.ndarray,
        next_raw_obs_out: np.ndarray,
        next_priv_obs_out: np.ndarray,
        info4_out: np.ndarray,
    ) -> None:
        c_f_ptr = ctypes.POINTER(ctypes.c_float)
        c_u8_ptr = ctypes.POINTER(ctypes.c_uint8)
        w = RolloutWeightsC(
            h1=int(weights_dict["aw0"].shape[0]),
            h2=int(weights_dict["aw1"].shape[0]),
            obs_mean=weights_dict["obs_mean"].ctypes.data_as(c_f_ptr),
            obs_inv_std=weights_dict["obs_inv_std"].ctypes.data_as(c_f_ptr),
            aw0=weights_dict["aw0"].ctypes.data_as(c_f_ptr),
            ab0=weights_dict["ab0"].ctypes.data_as(c_f_ptr),
            aw1=weights_dict["aw1"].ctypes.data_as(c_f_ptr),
            ab1=weights_dict["ab1"].ctypes.data_as(c_f_ptr),
            aw2=weights_dict["aw2"].ctypes.data_as(c_f_ptr),
            ab2=weights_dict["ab2"].ctypes.data_as(c_f_ptr),
            log_std=weights_dict["log_std"].ctypes.data_as(c_f_ptr),
        )
        self._lib.fve_collect_rollout(
            self._handle,
            ctypes.byref(w),
            rollout_steps,
            raw_obs_out.ctypes.data_as(c_f_ptr),
            norm_obs_out.ctypes.data_as(c_f_ptr),
            priv_obs_out.ctypes.data_as(c_f_ptr),
            act_out.ctypes.data_as(c_f_ptr),
            logp_out.ctypes.data_as(c_f_ptr),
            rew_out.ctypes.data_as(c_f_ptr),
            done_out.ctypes.data_as(c_u8_ptr),
            next_raw_obs_out.ctypes.data_as(c_f_ptr),
            next_priv_obs_out.ctypes.data_as(c_f_ptr),
            info4_out.ctypes.data_as(c_f_ptr),
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.fve_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
