// Lightweight column-major WebGL2 linear algebra (Vec3, Quat, Mat4).
// Matches VulkanRenderer / SimulationBridge right-handed Y-up coordinate system.

export function clamp(v, lo, hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

export function lerp(a, b, t) {
    return a + (b - a) * t;
}

export function v3Add(a, b) {
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
}

export function v3Sub(a, b) {
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
}

export function v3Scale(a, s) {
    return [a[0] * s, a[1] * s, a[2] * s];
}

export function v3Dot(a, b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

export function v3Cross(a, b) {
    return [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ];
}

export function v3Len(a) {
    return Math.hypot(a[0], a[1], a[2]);
}

export function v3Normalize(a, fallback = [0, 1, 0]) {
    const l = Math.hypot(a[0], a[1], a[2]);
    if (l < 1e-6) return [fallback[0], fallback[1], fallback[2]];
    return [a[0] / l, a[1] / l, a[2] / l];
}

export function m4Identity(out = new Float32Array(16)) {
    out.fill(0);
    out[0] = 1;
    out[5] = 1;
    out[10] = 1;
    out[15] = 1;
    return out;
}

export function m4Translation(x, y, z, out = new Float32Array(16)) {
    m4Identity(out);
    out[12] = x;
    out[13] = y;
    out[14] = z;
    return out;
}

export function m4Scale(sx, sy, sz, out = new Float32Array(16)) {
    out.fill(0);
    out[0] = sx;
    out[5] = sy;
    out[10] = sz;
    out[15] = 1;
    return out;
}

// Column-major matrix multiplication: out = a * b
export function m4Mul(a, b, out = new Float32Array(16)) {
    const a00 = a[0],  a01 = a[1],  a02 = a[2],  a03 = a[3];
    const a10 = a[4],  a11 = a[5],  a12 = a[6],  a13 = a[7];
    const a20 = a[8],  a21 = a[9],  a22 = a[10], a23 = a[11];
    const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

    for (let c = 0; c < 4; ++c) {
        const i = c * 4;
        const b0 = b[i], b1 = b[i + 1], b2 = b[i + 2], b3 = b[i + 3];
        out[i]     = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
        out[i + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
        out[i + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
        out[i + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
    }
    return out;
}

// Quaternion (x, y, z, w) -> TRS column-major Mat4
export function m4FromTRS(pos, quat, scale, out = new Float32Array(16)) {
    const x = quat[0], y = quat[1], z = quat[2], w = quat[3];
    const xx = x * x, yy = y * y, zz = z * z;
    const xy = x * y, xz = x * z, yz = y * z;
    const wx = w * x, wy = w * y, wz = w * z;
    const sx = scale[0], sy = scale[1], sz = scale[2];

    out[0] = (1 - 2 * (yy + zz)) * sx;
    out[1] = (2 * (xy + wz)) * sx;
    out[2] = (2 * (xz - wy)) * sx;
    out[3] = 0;

    out[4] = (2 * (xy - wz)) * sy;
    out[5] = (1 - 2 * (xx + zz)) * sy;
    out[6] = (2 * (yz + wx)) * sy;
    out[7] = 0;

    out[8]  = (2 * (xz + wy)) * sz;
    out[9]  = (2 * (yz - wx)) * sz;
    out[10] = (1 - 2 * (xx + yy)) * sz;
    out[11] = 0;

    out[12] = pos[0];
    out[13] = pos[1];
    out[14] = pos[2];
    out[15] = 1;
    return out;
}

export function quatFromAxisAngle(axis, angleRad) {
    const h = angleRad * 0.5;
    const s = Math.sin(h);
    const n = v3Normalize(axis, [0, 1, 0]);
    return [n[0] * s, n[1] * s, n[2] * s, Math.cos(h)];
}

// Numerically stable quaternion (x, y, z, w) from upper-left 3x3 rotation of column-major Mat4.
export function mat4ToQuat(m, out = [0, 0, 0, 1]) {
    const m00 = m[0], m01 = m[4], m02 = m[8];
    const m10 = m[1], m11 = m[5], m12 = m[9];
    const m20 = m[2], m21 = m[6], m22 = m[10];
    const tr = m00 + m11 + m22;
    if (tr > 0) {
        const S = Math.sqrt(tr + 1.0) * 2.0;
        out[3] = 0.25 * S;
        out[0] = (m21 - m12) / S;
        out[1] = (m02 - m20) / S;
        out[2] = (m10 - m01) / S;
    } else if (m00 > m11 && m00 > m22) {
        const S = Math.sqrt(1.0 + m00 - m11 - m22) * 2.0;
        out[3] = (m21 - m12) / S;
        out[0] = 0.25 * S;
        out[1] = (m01 + m10) / S;
        out[2] = (m02 + m20) / S;
    } else if (m11 > m22) {
        const S = Math.sqrt(1.0 + m11 - m00 - m22) * 2.0;
        out[3] = (m02 - m20) / S;
        out[0] = (m01 + m10) / S;
        out[1] = 0.25 * S;
        out[2] = (m12 + m21) / S;
    } else {
        const S = Math.sqrt(1.0 + m22 - m00 - m11) * 2.0;
        out[3] = (m10 - m01) / S;
        out[0] = (m02 + m20) / S;
        out[1] = (m12 + m21) / S;
        out[2] = 0.25 * S;
    }
    const len = Math.hypot(out[0], out[1], out[2], out[3]) || 1.0;
    out[0] /= len; out[1] /= len; out[2] /= len; out[3] /= len;
    return out;
}

// Standard WebGL2 / OpenGL right-handed perspective matrix (NDC Z in [-1, 1])
export function m4Perspective(fovYRad, aspect, zNear, zFar, out = new Float32Array(16)) {
    out.fill(0);
    const f = 1.0 / Math.tan(fovYRad * 0.5);
    out[0] = f / Math.max(aspect, 1e-4);
    out[5] = f;
    out[10] = -(zFar + zNear) / (zFar - zNear);
    out[11] = -1;
    out[14] = -(2 * zFar * zNear) / (zFar - zNear);
    return out;
}

// Standard WebGL2 / OpenGL right-handed orthographic matrix (NDC Z in [-1, 1])
export function m4Ortho(left, right, bottom, top, zNear, zFar, out = new Float32Array(16)) {
    out.fill(0);
    out[0] = 2 / (right - left);
    out[5] = 2 / (top - bottom);
    out[10] = -2 / (zFar - zNear);
    out[12] = -(right + left) / (right - left);
    out[13] = -(top + bottom) / (top - bottom);
    out[14] = -(zFar + zNear) / (zFar - zNear);
    out[15] = 1;
    return out;
}

export function m4LookAt(eye, target, up, out = new Float32Array(16)) {
    const f = v3Normalize(v3Sub(target, eye), [0, 0, -1]);
    const s = v3Normalize(v3Cross(f, up), [1, 0, 0]);
    const u = v3Cross(s, f);

    out[0] = s[0];  out[4] = s[1];  out[8]  = s[2];  out[12] = -v3Dot(s, eye);
    out[1] = u[0];  out[5] = u[1];  out[9]  = u[2];  out[13] = -v3Dot(u, eye);
    out[2] = -f[0]; out[6] = -f[1]; out[10] = -f[2]; out[14] = v3Dot(f, eye);
    out[3] = 0;     out[7] = 0;     out[11] = 0;     out[15] = 1;
    return out;
}

export function m4TransformVec4(m, v) {
    return [
        m[0] * v[0] + m[4] * v[1] + m[8]  * v[2] + m[12] * v[3],
        m[1] * v[0] + m[5] * v[1] + m[9]  * v[2] + m[13] * v[3],
        m[2] * v[0] + m[6] * v[1] + m[10] * v[2] + m[14] * v[3],
        m[3] * v[0] + m[7] * v[1] + m[11] * v[2] + m[15] * v[3],
    ];
}

export function m4TransformPoint(m, p) {
    return [
        m[0] * p[0] + m[4] * p[1] + m[8]  * p[2] + m[12],
        m[1] * p[0] + m[5] * p[1] + m[9]  * p[2] + m[13],
        m[2] * p[0] + m[6] * p[1] + m[10] * p[2] + m[14],
    ];
}

// General 4x4 matrix inverse (returns null if singular).
export function m4Invert(m, out = new Float32Array(16)) {
    const a00 = m[0],  a01 = m[1],  a02 = m[2],  a03 = m[3];
    const a10 = m[4],  a11 = m[5],  a12 = m[6],  a13 = m[7];
    const a20 = m[8],  a21 = m[9],  a22 = m[10], a23 = m[11];
    const a30 = m[12], a31 = m[13], a32 = m[14], a33 = m[15];

    const b00 = a00 * a11 - a01 * a10;
    const b01 = a00 * a12 - a02 * a10;
    const b02 = a00 * a13 - a03 * a10;
    const b03 = a01 * a12 - a02 * a11;
    const b04 = a01 * a13 - a03 * a11;
    const b05 = a02 * a13 - a03 * a12;
    const b06 = a20 * a31 - a21 * a30;
    const b07 = a20 * a32 - a22 * a30;
    const b08 = a20 * a33 - a23 * a30;
    const b09 = a21 * a32 - a22 * a31;
    const b10 = a21 * a33 - a23 * a31;
    const b11 = a22 * a33 - a23 * a32;

    let det = b00 * b11 - b01 * b10 + b02 * b09 + b03 * b08 - b04 * b07 + b05 * b06;
    if (Math.abs(det) < 1e-10) return null;
    det = 1.0 / det;

    out[0]  = (a11 * b11 - a12 * b10 + a13 * b09) * det;
    out[1]  = (a02 * b10 - a01 * b11 - a03 * b09) * det;
    out[2]  = (a31 * b05 - a32 * b04 + a33 * b03) * det;
    out[3]  = (a22 * b04 - a21 * b05 - a23 * b03) * det;
    out[4]  = (a12 * b08 - a10 * b11 - a13 * b07) * det;
    out[5]  = (a00 * b11 - a02 * b08 + a03 * b07) * det;
    out[6]  = (a32 * b02 - a30 * b05 - a33 * b01) * det;
    out[7]  = (a20 * b05 - a22 * b02 + a23 * b01) * det;
    out[8]  = (a10 * b10 - a11 * b08 + a13 * b06) * det;
    out[9]  = (a01 * b08 - a00 * b10 - a03 * b06) * det;
    out[10] = (a30 * b04 - a31 * b02 + a33 * b00) * det;
    out[11] = (a21 * b02 - a20 * b04 - a23 * b00) * det;
    out[12] = (a11 * b07 - a10 * b09 - a12 * b06) * det;
    out[13] = (a00 * b09 - a01 * b07 + a02 * b06) * det;
    out[14] = (a31 * b01 - a30 * b03 - a32 * b00) * det;
    out[15] = (a20 * b03 - a21 * b01 + a22 * b00) * det;
    return out;
}
