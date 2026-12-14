"""Damped-least-squares inverse kinematics on the TX60 flange site (MuJoCo Jacobians)."""
from __future__ import annotations

import mujoco
import numpy as np

from scene import ARM_JOINTS


def rot_err(R_des: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Rotation vector of R_des R^T (world frame)."""
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, (R_des @ R.T).ravel())
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def tool_down_rotation(yaw: float) -> np.ndarray:
    """Flange orientation with the approach axis (z) pointing down and the finger axis (x) at `yaw`."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


class FlangeIK:
    """Solves for the 6 arm joints that put the flange site at (p, R). TCP offset handled by caller."""

    def __init__(self, model: mujoco.MjModel, site: str = "flange", damping: float = 1e-2):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site(site).id
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.lo = np.array([model.joint(j).range[0] for j in ARM_JOINTS])
        self.hi = np.array([model.joint(j).range[1] for j in ARM_JOINTS])
        self.lam = damping
        # flange site orientation relative to the tool frame we command (flange site has x along link_6 z)
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))

    def site_pose(self, q: np.ndarray):
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()

    def solve(self, p_des, R_des, q0, iters: int = 200, tol: float = 1e-5):
        """R_des is the orientation of the *link_6 frame* (z = approach). Returns (q, pos_err_norm)."""
        q = np.array(q0, float)
        for _ in range(iters):
            p, Rs = self.site_pose(q)
            R = Rs @ self._site_to_link6
            e = np.concatenate([p_des - p, rot_err(R_des, R)])
            if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 10 * tol:
                break
            mujoco.mj_jacSite(self.m, self.d, self.jacp, self.jacr, self.site)
            J = np.vstack([self.jacp[:, self.dadr], self.jacr[:, self.dadr]])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam ** 2 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        p, Rs = self.site_pose(q)
        return q, float(np.linalg.norm(p_des - p))

    @property
    def _site_to_link6(self):
        # flange site quat (in link_6) rotates link_6 -> site; we want R_link6 = R_site @ R_site_in_link6^T
        if not hasattr(self, "_s2l"):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, self.m.site_quat[self.site])
            self._s2l = R.reshape(3, 3).T
        return self._s2l
