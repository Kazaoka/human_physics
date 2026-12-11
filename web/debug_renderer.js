// WebGL debug renderer for the Human Physics Simulator.
// This file only converts geometry received from the C++ snapshot into draw calls.
// It does not compute any body state, motion, or physics.
(function (global) {
  "use strict";

  const RENDER = {
    gridHalfExtentMeters: 3.0,
    gridStepMeters: 0.5,
    axisLengthMeters: 1.0,
    targetMarkerHalfSizeMeters: 0.08,
    floorZMeters: 0.0,
    gridLiftMeters: 0.002,
    fovYRadians: Math.PI / 4,
    nearPlaneMeters: 0.05,
    farPlaneMeters: 100.0,
    jointPointSizePx: 7.0,
    eyePointSizePx: 9.0,
    ambientLight: 0.45,
    diffuseLight: 0.55,
    lightDirection: [0.35, -0.45, 0.82],
    camera: {
      centerXMeters: 0.0,
      centerYMeters: 0.0,
      centerZMeters: 0.9,
      yawRadians: 0.5,
      pitchRadians: 0.25,
      distanceMeters: 4.5
    },
    cameraPitchLimitRadians: 1.45,
    cameraMinDistanceMeters: 0.8,
    cameraMaxDistanceMeters: 30.0,
    orbitRadiansPerPixel: 0.006,
    zoomExponentPerPixel: 0.0015,
    panMetersPerPixelPerDistance: 0.0015
  };

  const COLORS = {
    floor: [0.11, 0.14, 0.19],
    grid: [0.28, 0.33, 0.42],
    axisX: [0.95, 0.3, 0.3],
    axisY: [0.35, 0.9, 0.35],
    axisZ: [0.35, 0.6, 1.0],
    target: [1.0, 0.35, 0.85],
    targetDrop: [0.6, 0.4, 0.6],
    bodyLeft: [0.45, 0.68, 0.98],
    bodyRight: [0.98, 0.62, 0.35],
    bodyCenter: [0.82, 0.84, 0.86],
    joint: [1.0, 0.95, 0.4],
    eye: [0.3, 1.0, 1.0],
    box: [0.9, 0.68, 0.35],
    contact: [1.0, 0.25, 0.25],
    pendulumParent: [0.55, 0.62, 0.72],
    pendulumChild: [0.32, 0.85, 0.62],
    singleLeg: [0.95, 0.55, 0.25],
    supportHull: [0.2, 0.95, 0.55],
    comMarker: [1.0, 0.85, 0.15],
    headRay: [1.0, 0.92, 0.25],
    chestRay: [1.0, 0.58, 0.20],
    reachComfort: [0.25, 0.85, 0.95],
    reachMax: [0.55, 0.45, 0.95],
    obstacle: [0.88, 0.32, 0.36],
    navPath: [0.35, 0.98, 0.65]
  };

  const VERTEX_SHADER = [
    "attribute vec3 aPosition;",
    "attribute vec3 aColor;",
    "uniform mat4 uViewProjection;",
    "uniform float uPointSize;",
    "varying vec3 vColor;",
    "void main() {",
    "  gl_Position = uViewProjection * vec4(aPosition, 1.0);",
    "  gl_PointSize = uPointSize;",
    "  vColor = aColor;",
    "}"
  ].join("\n");

  const FRAGMENT_SHADER = [
    "precision mediump float;",
    "varying vec3 vColor;",
    "void main() {",
    "  gl_FragColor = vec4(vColor, 1.0);",
    "}"
  ].join("\n");

  // ---- Small column-major mat4 / vec3 helpers ----

  function vec3Sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function vec3Add(a, b) { return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]; }
  function vec3Scale(a, s) { return [a[0] * s, a[1] * s, a[2] * s]; }
  function vec3Dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function vec3Cross(a, b) {
    return [
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0]
    ];
  }
  function vec3Length(a) { return Math.sqrt(vec3Dot(a, a)); }
  function vec3Normalize(a) {
    const len = vec3Length(a);
    return len > 1e-12 ? vec3Scale(a, 1.0 / len) : [0, 0, 0];
  }

  function mat4Perspective(fovY, aspect, near, far) {
    const f = 1.0 / Math.tan(fovY / 2.0);
    const nf = 1.0 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2.0 * far * near * nf, 0
    ]);
  }

  function mat4LookAt(eye, center, up) {
    const z = vec3Normalize(vec3Sub(eye, center));
    const x = vec3Normalize(vec3Cross(up, z));
    const y = vec3Cross(z, x);
    return new Float32Array([
      x[0], y[0], z[0], 0,
      x[1], y[1], z[1], 0,
      x[2], y[2], z[2], 0,
      -vec3Dot(x, eye), -vec3Dot(y, eye), -vec3Dot(z, eye), 1
    ]);
  }

  function mat4Multiply(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        let sum = 0;
        for (let k = 0; k < 4; k++) {
          sum += a[row + 4 * k] * b[k + 4 * col];
        }
        out[row + 4 * col] = sum;
      }
    }
    return out;
  }

  function compileShader(gl, type, source) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source);
    gl.compileShader(shader);
    if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(shader);
      gl.deleteShader(shader);
      throw new Error("Shader compile failed: " + log);
    }
    return shader;
  }

  function createProgram(gl, vsSource, fsSource) {
    const program = gl.createProgram();
    gl.attachShader(program, compileShader(gl, gl.VERTEX_SHADER, vsSource));
    gl.attachShader(program, compileShader(gl, gl.FRAGMENT_SHADER, fsSource));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
      throw new Error("Program link failed: " + gl.getProgramInfoLog(program));
    }
    return program;
  }

  // ---- Geometry builders (vertices are interleaved x,y,z,r,g,b) ----

  function pushVertex(out, p, color) {
    out.push(p[0], p[1], p[2], color[0], color[1], color[2]);
  }

  function pushLine(out, a, b, color) {
    pushVertex(out, a, color);
    pushVertex(out, b, color);
  }

  function pushQuad(out, p0, p1, p2, p3, color) {
    pushVertex(out, p0, color);
    pushVertex(out, p1, color);
    pushVertex(out, p2, color);
    pushVertex(out, p0, color);
    pushVertex(out, p2, color);
    pushVertex(out, p3, color);
  }

  function shadeColor(color, normal) {
    const lambert = Math.max(0.0, vec3Dot(normal, RENDER.lightDirection));
    const factor = RENDER.ambientLight + RENDER.diffuseLight * lambert;
    return [color[0] * factor, color[1] * factor, color[2] * factor];
  }

  // Axis-aligned-to-segment box with square cross-section.
  function pushBox(out, a, b, halfThickness, baseColor) {
    const d = vec3Sub(b, a);
    const len = vec3Length(d);
    if (len < 1e-9) {
      return;
    }
    const dir = vec3Scale(d, 1.0 / len);
    const ref = Math.abs(dir[2]) < 0.9 ? [0, 0, 1] : [1, 0, 0];
    const u = vec3Normalize(vec3Cross(dir, ref));
    const v = vec3Cross(u, dir);
    const h = halfThickness;

    const sideFaces = [
      { n: u, w: v },
      { n: vec3Scale(u, -1), w: v },
      { n: v, w: u },
      { n: vec3Scale(v, -1), w: u }
    ];
    for (const face of sideFaces) {
      const color = shadeColor(baseColor, face.n);
      const offset = vec3Scale(face.n, h);
      const wOff = vec3Scale(face.w, h);
      const a0 = vec3Add(a, vec3Sub(offset, wOff));
      const a1 = vec3Add(a, vec3Add(offset, wOff));
      const b1 = vec3Add(b, vec3Add(offset, wOff));
      const b0 = vec3Add(b, vec3Sub(offset, wOff));
      pushQuad(out, a0, a1, b1, b0, color);
    }

    const capCorners = (p) => [
      vec3Add(p, vec3Add(vec3Scale(u, h), vec3Scale(v, h))),
      vec3Add(p, vec3Add(vec3Scale(u, -h), vec3Scale(v, h))),
      vec3Add(p, vec3Add(vec3Scale(u, -h), vec3Scale(v, -h))),
      vec3Add(p, vec3Add(vec3Scale(u, h), vec3Scale(v, -h)))
    ];
    const endCap = shadeColor(baseColor, dir);
    const startCap = shadeColor(baseColor, vec3Scale(dir, -1));
    const bc = capCorners(b);
    const ac = capCorners(a);
    pushQuad(out, bc[0], bc[1], bc[2], bc[3], endCap);
    pushQuad(out, ac[0], ac[3], ac[2], ac[1], startCap);
  }

  const DOG_COAT_PALETTES = {
    shiba: {
      muzzle: [0.95, 0.83, 0.65],
      brow: [0.95, 0.83, 0.65],
      ear: [0.46, 0.28, 0.17],
      pawTail: [0.43, 0.27, 0.18],
      leftLimb: [0.74, 0.53, 0.36],
      rightLimb: [0.93, 0.70, 0.44],
      head: [0.87, 0.63, 0.39],
      body: [0.66, 0.42, 0.24]
    },
    retriever: {
      muzzle: [0.97, 0.90, 0.74],
      brow: [0.96, 0.87, 0.68],
      ear: [0.76, 0.56, 0.28],
      pawTail: [0.74, 0.54, 0.28],
      leftLimb: [0.86, 0.69, 0.41],
      rightLimb: [0.98, 0.83, 0.52],
      head: [0.92, 0.75, 0.46],
      body: [0.83, 0.65, 0.36]
    },
    toy: {
      muzzle: [0.98, 0.90, 0.83],
      brow: [0.98, 0.89, 0.80],
      ear: [0.64, 0.41, 0.28],
      pawTail: [0.58, 0.37, 0.25],
      leftLimb: [0.80, 0.56, 0.41],
      rightLimb: [0.96, 0.75, 0.56],
      head: [0.88, 0.65, 0.48],
      body: [0.76, 0.51, 0.35]
    },
    dachshund: {
      muzzle: [0.85, 0.54, 0.27],
      brow: [0.90, 0.60, 0.31],
      ear: [0.17, 0.13, 0.13],
      pawTail: [0.72, 0.43, 0.21],
      leftLimb: [0.58, 0.36, 0.20],
      rightLimb: [0.92, 0.62, 0.32],
      head: [0.26, 0.20, 0.18],
      body: [0.22, 0.17, 0.16]
    },
    bulldog: {
      muzzle: [0.26, 0.22, 0.22],
      brow: [0.93, 0.89, 0.84],
      ear: [0.54, 0.41, 0.31],
      pawTail: [0.90, 0.86, 0.81],
      leftLimb: [0.76, 0.64, 0.52],
      rightLimb: [0.94, 0.77, 0.55],
      head: [0.83, 0.72, 0.60],
      body: [0.72, 0.58, 0.44]
    }
  };

  function colorForSegment(name, species, coatStyle) {
    if (species === "dog") {
      const pal = DOG_COAT_PALETTES[coatStyle] || DOG_COAT_PALETTES.shiba;
      if (name === "Nose") return [0.13, 0.10, 0.10];
      if (name === "Muzzle") return pal.muzzle;
      if (name.indexOf("Brow") === 0) return pal.brow;
      if (name.indexOf("EyeBall") === 0) return [0.10, 0.08, 0.08];
      if (name.indexOf("EyePupil") === 0) return [0.93, 0.98, 1.0];
      if (name.indexOf("Ear") === 0) return pal.ear;
      if (/^(Hand|Foot|Tail)/.test(name)) return pal.pawTail;
      if (name.includes("Left")) return pal.leftLimb;
      if (name.includes("Right")) return pal.rightLimb;
      return name === "Head" ? pal.head : pal.body;
    }
    if (name.indexOf("Left") >= 0) {
      return COLORS.bodyLeft;
    }
    if (name.indexOf("Right") >= 0) {
      return COLORS.bodyRight;
    }
    return COLORS.bodyCenter;
  }

  function pushFloor(out) {
    const e = RENDER.gridHalfExtentMeters;
    // Floor sits slightly below Z = 0 so axes and grid lines at the same height are not hidden.
    const z = RENDER.floorZMeters - RENDER.gridLiftMeters;
    pushQuad(
      out,
      [-e, -e, z], [e, -e, z], [e, e, z], [-e, e, z],
      COLORS.floor
    );
  }

  function pushGrid(out) {
    const e = RENDER.gridHalfExtentMeters;
    const step = RENDER.gridStepMeters;
    const z = RENDER.floorZMeters + RENDER.gridLiftMeters;
    for (let t = -e; t <= e + 1e-9; t += step) {
      // Center lines are skipped; the axes are drawn there instead.
      if (Math.abs(t) < 1e-9) {
        continue;
      }
      pushLine(out, [t, -e, z], [t, e, z], COLORS.grid);
      pushLine(out, [-e, t, z], [e, t, z], COLORS.grid);
    }
  }

  function pushAxes(out) {
    const len = RENDER.axisLengthMeters;
    const origin = [0, 0, RENDER.floorZMeters + 2.0 * RENDER.gridLiftMeters];
    pushLine(out, origin, vec3Add(origin, [len, 0, 0]), COLORS.axisX);
    pushLine(out, origin, vec3Add(origin, [0, len, 0]), COLORS.axisY);
    pushLine(out, origin, vec3Add(origin, [0, 0, len]), COLORS.axisZ);
  }

  function pushTarget(out, target) {
    const p = [target.x, target.y, target.z];
    const s = RENDER.targetMarkerHalfSizeMeters;
    pushLine(out, vec3Add(p, [-s, 0, 0]), vec3Add(p, [s, 0, 0]), COLORS.target);
    pushLine(out, vec3Add(p, [0, -s, 0]), vec3Add(p, [0, s, 0]), COLORS.target);
    pushLine(out, vec3Add(p, [0, 0, -s]), vec3Add(p, [0, 0, s]), COLORS.target);
    pushLine(out, p, [target.x, target.y, RENDER.floorZMeters], COLORS.targetDrop);
  }

  function pushBodyBoxes(out, segments, species, coatStyle) {
    for (const segment of segments) {
      if (segment.axes) {
        pushOrientedBox(out, segment.center, segment.axes, segment.halfExtents, colorForSegment(segment.name, species, coatStyle));
        continue;
      }
      pushBox(
        out,
        segment.start,
        segment.end,
        segment.halfThicknessMeters,
        colorForSegment(segment.name, species, coatStyle)
      );
    }
  }

  // corners: 8 world-space vertices. Index bit 0/1/2 selects +x/+y/+z (see C++ DropTestScenario).
  const BOX_FACES = [
    [0, 1, 3, 2], [4, 5, 7, 6],
    [0, 2, 6, 4], [1, 3, 7, 5],
    [0, 1, 5, 4], [2, 3, 7, 6]
  ];

  function pushCornerBox(out, corners, baseColor) {
    if (!corners || corners.length !== 8) {
      return;
    }
    let center = [0, 0, 0];
    for (const c of corners) {
      center = vec3Add(center, c);
    }
    center = vec3Scale(center, 1.0 / 8.0);

    for (const face of BOX_FACES) {
      const p0 = corners[face[0]];
      const p1 = corners[face[1]];
      const p3 = corners[face[3]];
      const faceCenter = vec3Scale(
        vec3Add(vec3Add(p0, p1), vec3Add(corners[face[2]], p3)), 0.25);
      // Orient the face normal outward (away from the box center).
      let normal = vec3Normalize(vec3Cross(vec3Sub(p1, p0), vec3Sub(p3, p0)));
      if (vec3Dot(normal, vec3Sub(faceCenter, center)) < 0) {
        normal = vec3Scale(normal, -1);
      }
      const color = shadeColor(baseColor, normal);
      pushQuad(out, p0, p1, corners[face[2]], p3, color);
    }
  }

  // Box with its full orientation. axes = [xAxis, yAxis, zAxis] in world space.
  function pushOrientedBox(out, center, axes, halfExtents, baseColor) {
    const corners = [];
    for (let i = 0; i < 8; ++i) {
      const sx = i & 1 ? 1.0 : -1.0;
      const sy = i & 2 ? 1.0 : -1.0;
      const sz = i & 4 ? 1.0 : -1.0;
      corners.push(
        vec3Add(
          center,
          vec3Add(
            vec3Scale(axes[0], sx * halfExtents[0]),
            vec3Add(vec3Scale(axes[1], sy * halfExtents[1]), vec3Scale(axes[2], sz * halfExtents[2]))
          )
        )
      );
    }
    pushCornerBox(out, corners, baseColor);
  }

  // Splits joint list into regular joints and eye markers (eyes use a distinct color/size).
  function collectJointPoints(joints) {
    const jointPoints = [];
    const eyePoints = [];
    for (const joint of joints) {
      if (joint.name.indexOf("Eye") === 0) {
        eyePoints.push(joint.position);
      } else {
        jointPoints.push(joint.position);
      }
    }
    return { jointPoints, eyePoints };
  }

  class DebugRenderer {
    constructor(canvas) {
      this.canvas = canvas;
      const gl = canvas.getContext("webgl", { antialias: true }) ||
        canvas.getContext("experimental-webgl");
      if (!gl) {
        throw new Error("WebGL is not available in this browser");
      }
      this.gl = gl;
      this.program = createProgram(gl, VERTEX_SHADER, FRAGMENT_SHADER);
      this.attribPosition = gl.getAttribLocation(this.program, "aPosition");
      this.attribColor = gl.getAttribLocation(this.program, "aColor");
      this.uniformViewProjection = gl.getUniformLocation(this.program, "uViewProjection");
      this.uniformPointSize = gl.getUniformLocation(this.program, "uPointSize");
      this.vertexBuffer = gl.createBuffer();

      this.options = {
        floor: true,
        grid: true,
        axes: true,
        target: true,
        body: true,
        joints: true,
        gaze: true,
        reachZone: true,
        box: true,
        pendulum: true,
        singleLeg: true,
        lowerBody: true
      };
      this.camera = {
        centerX: RENDER.camera.centerXMeters,
        centerY: RENDER.camera.centerYMeters,
        centerZ: RENDER.camera.centerZMeters,
        yaw: RENDER.camera.yawRadians,
        pitch: RENDER.camera.pitchRadians,
        distance: RENDER.camera.distanceMeters
      };

      gl.enable(gl.DEPTH_TEST);
      gl.disable(gl.CULL_FACE);
      gl.clearColor(0.06, 0.08, 0.11, 1.0);
    }

    setOption(name, enabled) {
      if (Object.prototype.hasOwnProperty.call(this.options, name)) {
        this.options[name] = Boolean(enabled);
      }
    }

    resetCamera(species) {
      const c = RENDER.camera;
      this.camera = {
        centerX: c.centerXMeters,
        centerY: c.centerYMeters,
        centerZ: species === "dog" ? 0.48 : c.centerZMeters,
        yaw: c.yawRadians,
        pitch: c.pitchRadians,
        distance: c.distanceMeters
      };
    }

    orbitByPixels(dxPx, dyPx) {
      this.camera.yaw -= dxPx * RENDER.orbitRadiansPerPixel;
      this.camera.pitch = Math.max(
        -RENDER.cameraPitchLimitRadians,
        Math.min(RENDER.cameraPitchLimitRadians, this.camera.pitch + dyPx * RENDER.orbitRadiansPerPixel)
      );
    }

    zoomByWheel(deltaY) {
      const factor = Math.exp(deltaY * RENDER.zoomExponentPerPixel);
      this.camera.distance = Math.max(
        RENDER.cameraMinDistanceMeters,
        Math.min(RENDER.cameraMaxDistanceMeters, this.camera.distance * factor)
      );
    }

    panByPixels(dxPx, dyPx) {
      const eye = this.eyePosition();
      const center = [this.camera.centerX, this.camera.centerY, this.camera.centerZ];
      const forward = vec3Normalize(vec3Sub(center, eye));
      const right = vec3Normalize(vec3Cross(forward, [0, 0, 1]));
      const up = vec3Cross(right, forward);
      const s = this.camera.distance * RENDER.panMetersPerPixelPerDistance;
      const moved = vec3Add(
        center,
        vec3Add(vec3Scale(right, -dxPx * s), vec3Scale(up, dyPx * s))
      );
      this.camera.centerX = moved[0];
      this.camera.centerY = moved[1];
      this.camera.centerZ = moved[2];
    }

    eyePosition() {
      const c = this.camera;
      const cp = Math.cos(c.pitch);
      return [
        c.centerX + c.distance * cp * Math.cos(c.yaw),
        c.centerY + c.distance * cp * Math.sin(c.yaw),
        c.centerZ + c.distance * Math.sin(c.pitch)
      ];
    }

    describeCamera() {
      const c = this.camera;
      const deg = (r) => (r * 180 / Math.PI).toFixed(1);
      return "水平角 " + deg(c.yaw) + "°, 仰角 " + deg(c.pitch) +
        "°, 距離 " + c.distance.toFixed(2) + " m";
    }

    resizeToDisplaySize() {
      const dpr = global.devicePixelRatio || 1;
      const width = Math.max(1, Math.floor(this.canvas.clientWidth * dpr));
      const height = Math.max(1, Math.floor(this.canvas.clientHeight * dpr));
      if (this.canvas.width !== width || this.canvas.height !== height) {
        this.canvas.width = width;
        this.canvas.height = height;
      }
    }

    computeViewProjection() {
      const aspect = this.canvas.width / this.canvas.height;
      const proj = mat4Perspective(
        RENDER.fovYRadians, aspect, RENDER.nearPlaneMeters, RENDER.farPlaneMeters);
      const eye = this.eyePosition();
      const center = [this.camera.centerX, this.camera.centerY, this.camera.centerZ];
      const view = mat4LookAt(eye, center, [0, 0, 1]);
      return mat4Multiply(proj, view);
    }

    drawVertices(vertices, mode, pointSize) {
      if (vertices.length === 0) {
        return;
      }
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.vertexBuffer);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(vertices), gl.DYNAMIC_DRAW);
      const stride = 6 * Float32Array.BYTES_PER_ELEMENT;
      gl.enableVertexAttribArray(this.attribPosition);
      gl.vertexAttribPointer(this.attribPosition, 3, gl.FLOAT, false, stride, 0);
      gl.enableVertexAttribArray(this.attribColor);
      gl.vertexAttribPointer(this.attribColor, 3, gl.FLOAT, false, stride, 3 * Float32Array.BYTES_PER_ELEMENT);
      gl.uniform1f(this.uniformPointSize, pointSize);
      gl.drawArrays(mode, 0, vertices.length / 6);
    }

    // scene: { pose, box (8 corners), contacts ([position]), target } — each optional
    render(scene) {
      this.resizeToDisplaySize();
      const gl = this.gl;
      gl.viewport(0, 0, this.canvas.width, this.canvas.height);
      gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.useProgram(this.program);
      gl.uniformMatrix4fv(this.uniformViewProjection, false, this.computeViewProjection());

      const triangles = [];
      const lines = [];
      const jointPoints = [];
      const eyePoints = [];
      const contactPoints = [];

      if (this.options.floor) {
        pushFloor(triangles);
      }
      if (this.options.grid) {
        pushGrid(lines);
      }
      if (this.options.axes) {
        pushAxes(lines);
      }
      if (this.options.target && scene.target) {
        pushTarget(lines, scene.target);
      }
      if (this.options.box && scene.box) {
        pushCornerBox(triangles, scene.box, COLORS.box);
      }
      if (scene.pose) {
        if (this.options.body) {
          pushBodyBoxes(triangles, scene.pose.segments, scene.species, scene.fullBody?.coatStyle);
        }
        if (this.options.joints) {
          const grouped = collectJointPoints(scene.pose.joints);
          for (const p of grouped.jointPoints) {
            pushVertex(jointPoints, p, COLORS.joint);
          }
          for (const p of grouped.eyePoints) {
            pushVertex(eyePoints, p, COLORS.eye);
          }
        }
      }

      if (this.options.box && scene.contacts) {
        for (const p of scene.contacts) {
          pushVertex(contactPoints, p, COLORS.contact);
        }
      }
      if (this.options.box && scene.forceVector) {
        const fv = scene.forceVector;
        // Lever arm r from center of mass to application point (cyan)
        pushLine(lines, fv.center, fv.point, COLORS.eye);
        // Applied force vector F scaled for visibility (magenta)
        const forceTip = vec3Add(fv.point, vec3Scale(fv.force, 0.015));
        pushLine(lines, fv.point, forceTip, COLORS.target);
      }
      if (this.options.pendulum && scene.pendulum) {
        const pd = scene.pendulum;
        pushBox(
          triangles,
          pd.parentStart,
          pd.parentEnd,
          pd.parentHalfThicknessMeters,
          COLORS.pendulumParent
        );
        pushBox(
          triangles,
          pd.childStart,
          pd.childEnd,
          pd.childHalfThicknessMeters,
          COLORS.pendulumChild
        );
        pushLine(lines, pd.anchorWorld, pd.targetTipWorld, COLORS.target);
        pushVertex(jointPoints, pd.anchorWorld, COLORS.joint);
      }
      if (this.options.singleLeg && scene.singleLeg) {
        const sl = scene.singleLeg;
        for (const seg of sl.segments || []) {
          const col = seg.name === "LegPelvis" ? COLORS.pendulumParent : COLORS.singleLeg;
          pushBox(triangles, seg.start, seg.end, seg.halfThicknessMeters, col);
        }
        for (const jp of sl.jointPositions || []) {
          pushVertex(jointPoints, jp, COLORS.joint);
        }
        for (const cp of sl.contactPositions || []) {
          pushVertex(contactPoints, cp, COLORS.contact);
        }
      }
      if (this.options.lowerBody && scene.lowerBody) {
        const lb = scene.lowerBody;
        for (const seg of lb.segments || []) {
          const col =
            seg.name.indexOf("Left") >= 0
              ? COLORS.bodyLeft
              : seg.name.indexOf("Right") >= 0
                ? COLORS.bodyRight
                : COLORS.bodyCenter;
          pushBox(triangles, seg.start, seg.end, seg.halfThicknessMeters, col);
        }
        const hull = lb.supportPolygon || [];
        if (hull.length >= 2) {
          for (let i = 0; i < hull.length; ++i) {
            const a = hull[i];
            const b = hull[(i + 1) % hull.length];
            pushLine(
              lines,
              [a[0], a[1], RENDER.floorZMeters + 0.004],
              [b[0], b[1], RENDER.floorZMeters + 0.004],
              COLORS.supportHull
            );
          }
        }
        if (lb.centerOfMass && lb.projectedCenterOfMass) {
          const com = lb.centerOfMass;
          const proj = [
            lb.projectedCenterOfMass[0],
            lb.projectedCenterOfMass[1],
            RENDER.floorZMeters + 0.005
          ];
          pushLine(lines, com, proj, COLORS.comMarker);
          pushVertex(jointPoints, com, COLORS.comMarker);
          pushVertex(jointPoints, proj, COLORS.comMarker);
        }
        for (const cp of lb.contactPositions || []) {
          pushVertex(contactPoints, cp, COLORS.contact);
        }
      }
      if (this.options.body && scene.fullBody) {
        const fb = scene.fullBody;
        const hull = fb.supportPolygon || [];
        if (hull.length >= 2) {
          for (let i = 0; i < hull.length; ++i) {
            const a = hull[i];
            const b = hull[(i + 1) % hull.length];
            pushLine(
              lines,
              [a[0], a[1], RENDER.floorZMeters + 0.004],
              [b[0], b[1], RENDER.floorZMeters + 0.004],
              COLORS.supportHull
            );
          }
        }
        if (fb.centerOfMass && fb.projectedCenterOfMass) {
          const com = fb.centerOfMass;
          const proj = [
            fb.projectedCenterOfMass[0],
            fb.projectedCenterOfMass[1],
            RENDER.floorZMeters + 0.005
          ];
          pushLine(lines, com, proj, COLORS.comMarker);
          pushVertex(jointPoints, com, COLORS.comMarker);
          pushVertex(jointPoints, proj, COLORS.comMarker);
        }
        for (const cp of fb.contactPositions || []) {
          pushVertex(contactPoints, cp, COLORS.contact);
        }
        if (fb.pushActive && fb.pushPointWorld && fb.pushForceNewtons) {
          const p0 = fb.pushPointWorld;
          const p1 = vec3Add(p0, vec3Scale(fb.pushForceNewtons, 0.003));
          pushLine(lines, p0, p1, COLORS.target);
        }
        if (this.options.gaze) {
          const targPt = scene.target ? [scene.target.x, scene.target.y, scene.target.z] : null;
          if (fb.leftEyeOriginWorld && fb.leftEyeDirectionWorld) {
            const lLen = targPt
              ? Math.max(0.18, Math.min(0.85, vec3Length(vec3Sub(targPt, fb.leftEyeOriginWorld))))
              : 0.75;
            pushLine(
              lines,
              fb.leftEyeOriginWorld,
              vec3Add(fb.leftEyeOriginWorld, vec3Scale(fb.leftEyeDirectionWorld, lLen)),
              COLORS.eye
            );
          }
          if (fb.rightEyeOriginWorld && fb.rightEyeDirectionWorld) {
            const rLen = targPt
              ? Math.max(0.18, Math.min(0.85, vec3Length(vec3Sub(targPt, fb.rightEyeOriginWorld))))
              : 0.75;
            pushLine(
              lines,
              fb.rightEyeOriginWorld,
              vec3Add(fb.rightEyeOriginWorld, vec3Scale(fb.rightEyeDirectionWorld, rLen)),
              COLORS.eye
            );
          }
          if (fb.headOriginWorld && fb.headDirectionWorld) {
            pushLine(
              lines,
              fb.headOriginWorld,
              vec3Add(fb.headOriginWorld, vec3Scale(fb.headDirectionWorld, 0.55)),
              COLORS.headRay
            );
          }
          if (fb.chestOriginWorld && fb.chestDirectionWorld) {
            pushLine(
              lines,
              fb.chestOriginWorld,
              vec3Add(fb.chestOriginWorld, vec3Scale(fb.chestDirectionWorld, 0.50)),
              COLORS.chestRay
            );
          }
        }
        if (this.options.reachZone && fb.rightShoulderWorld) {
          const sh = fb.rightShoulderWorld;
          const rComfort = Number(fb.comfortableReachRadiusMeters || 0.57);
          const rMax = Number(fb.maximumReachRadiusMeters || 0.71);
          const baseYaw = Number(fb.pelvisYawWorldDegrees || 0.0) * (Math.PI / 180.0);
          const segs = 28;
          for (let i = 0; i < segs; ++i) {
            const a0 = baseYaw + (-0.65 + (1.30 * i) / segs) * Math.PI;
            const a1 = baseYaw + (-0.65 + (1.30 * (i + 1)) / segs) * Math.PI;
            pushLine(
              lines,
              [sh[0] + rComfort * Math.cos(a0), sh[1] + rComfort * Math.sin(a0), sh[2] - 0.15],
              [sh[0] + rComfort * Math.cos(a1), sh[1] + rComfort * Math.sin(a1), sh[2] - 0.15],
              COLORS.reachComfort
            );
            pushLine(
              lines,
              [sh[0] + rMax * Math.cos(a0), sh[1] + rMax * Math.sin(a0), sh[2] - 0.15],
              [sh[0] + rMax * Math.cos(a1), sh[1] + rMax * Math.sin(a1), sh[2] - 0.15],
              COLORS.reachMax
            );
          }
          if (fb.hasLookTarget && fb.handControlTargetWorld) {
            pushVertex(jointPoints, fb.handControlTargetWorld, COLORS.target);
          }
        }
        if (fb.isStepping && fb.nextFootTargetWorld) {
          const nf = fb.nextFootTargetWorld;
          const yaw = Number(fb.nextFootTargetYawRadians || 0.0);
          const cosY = Math.cos(yaw);
          const sinY = Math.sin(yaw);
          const z = RENDER.floorZMeters + 0.006;
          const hx = 0.115;
          const hy = 0.045;
          const cornerWorld = (lx, ly) => [
            nf[0] + lx * cosY - ly * sinY,
            nf[1] + lx * sinY + ly * cosY,
            z
          ];
          const c0 = cornerWorld(-hx, -hy);
          const c1 = cornerWorld(hx, -hy);
          const c2 = cornerWorld(hx, hy);
          const c3 = cornerWorld(-hx, hy);
          pushLine(lines, c0, c1, COLORS.eye);
          pushLine(lines, c1, c2, COLORS.eye);
          pushLine(lines, c2, c3, COLORS.eye);
          pushLine(lines, c3, c0, COLORS.eye);
          // Also draw a small toe-direction tick at the front edge of the foot target box
          const toeMid = cornerWorld(hx, 0.0);
          const toeTip = cornerWorld(hx + 0.04, 0.0);
          pushLine(lines, toeMid, toeTip, COLORS.eye);
        }
        if (fb.hasStandingTarget && fb.standingTargetWorld) {
          const st = fb.standingTargetWorld;
          const z = RENDER.floorZMeters + 0.007;
          const s = 0.14;
          pushLine(lines, [st[0] - s, st[1], z], [st[0] + s, st[1], z], COLORS.comMarker);
          pushLine(lines, [st[0], st[1] - s, z], [st[0], st[1] + s, z], COLORS.comMarker);
          pushLine(lines, [st[0] - s * 0.7, st[1] - s * 0.7, z], [st[0] + s * 0.7, st[1] + s * 0.7, z], COLORS.comMarker);
          pushLine(lines, [st[0] - s * 0.7, st[1] + s * 0.7, z], [st[0] + s * 0.7, st[1] - s * 0.7, z], COLORS.comMarker);
        }
      }
      if (scene.worldModel && Array.isArray(scene.worldModel.obstacles)) {
        for (const obs of scene.worldModel.obstacles) {
          if (obs.position && obs.halfExtents) {
            const p = obs.position;
            const he = obs.halfExtents;
            pushBox(
              triangles,
              [p[0], p[1], p[2] - he[2]],
              [p[0], p[1], p[2] + he[2]],
              Math.max(he[0], he[1]),
              COLORS.obstacle
            );
          }
        }
      }
      if (scene.strategyPlanner && scene.strategyPlanner.activeStrategy) {
        const act = scene.strategyPlanner.activeStrategy;
        const wps = act.waypoints || [];
        if (wps.length > 0 && scene.fullBody && scene.fullBody.projectedCenterOfMass) {
          let prev = [
            scene.fullBody.projectedCenterOfMass[0],
            scene.fullBody.projectedCenterOfMass[1],
            RENDER.floorZMeters + 0.008
          ];
          for (const wp of wps) {
            const next = [wp[0], wp[1], RENDER.floorZMeters + 0.008];
            pushLine(lines, prev, next, COLORS.navPath);
            pushVertex(jointPoints, next, COLORS.navPath);
            prev = next;
          }
        }
      }

      this.drawVertices(triangles, gl.TRIANGLES, 1.0);
      this.drawVertices(lines, gl.LINES, 1.0);
      this.drawVertices(jointPoints, gl.POINTS, RENDER.jointPointSizePx);
      this.drawVertices(eyePoints, gl.POINTS, scene.species === "dog" ? 6.0 : RENDER.eyePointSizePx);
      this.drawVertices(contactPoints, gl.POINTS, RENDER.jointPointSizePx);
    }
  }

  global.DebugRenderer = DebugRenderer;
  global.DebugRendererConstants = RENDER;
})(window);
