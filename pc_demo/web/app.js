// PHYSHUMAN PC v2.15.0 browser controller.
// Pure ES modules, zero external JS/CSS dependencies.
// Handles "PHS1" binary WebSocket snapshots, camera tracking, PC pointer/keyboard controls,
// Tilt drag-pad, heartbeat, and guaranteed browser-close shutdown beacon (/api/bye).

import {
    clamp, lerp, v3Normalize, m4Perspective, m4LookAt, m4Mul, m4TransformVec4,
} from './math.js';
import { PhyshumanRenderer } from './renderer.js';

const kSnapshotMagic = 0x31534850; // "PHS1" little-endian
const kStateNames = ['IDLE', 'WANDER', 'AVOID', 'MOVE', 'STUMBLE', 'FALLEN', 'GETUP'];
const kMaxTiltDeg = 12.0;

const canvas = document.getElementById('glCanvas');
const hudMeta = document.getElementById('hudMeta');
const connDot = document.getElementById('connDot');
const agentCountEl = document.getElementById('agentCount');
const loadingOverlay = document.getElementById('loadingOverlay');
const loadingText = document.getElementById('loadingText');
const errorOverlay = document.getElementById('errorOverlay');
const errorTitle = document.getElementById('errorTitle');
const errorText = document.getElementById('errorText');
const srStatus = document.getElementById('srStatus');

const btnRemove = document.getElementById('btnRemove');
const btnSpawn = document.getElementById('btnSpawn');
const btnGather = document.getElementById('btnGather');
const btnWalk = document.getElementById('btnWalk');
const btnJog = document.getElementById('btnJog');
const btnSpr = document.getElementById('btnSpr');
const btnXray = document.getElementById('btnXray');
const btnXmas = document.getElementById('btnXmas');
const btnNwyr = document.getElementById('btnNwyr');
const btnIce = document.getElementById('btnIce');
const btnTilt = document.getElementById('btnTilt');
const btnJump = document.getElementById('btnJump');
const btnJumpStyle = document.getElementById('btnJumpStyle');
const jumpPopover = document.getElementById('jumpPopover');
const jumpStyleLabel = document.getElementById('jumpStyleLabel');
const btnBall = document.getElementById('btnBall');
const btnImp = document.getElementById('btnImp');
const btnSlow = document.getElementById('btnSlow');
const btnMore = document.getElementById('btnMore');
const btnReset = document.getElementById('btnReset');
const tiltPopover = document.getElementById('tiltPopover');
const morePopover = document.getElementById('morePopover');
const tiltPad = document.getElementById('tiltPad');
const tiltKnob = document.getElementById('tiltKnob');
const tiltReadout = document.getElementById('tiltReadout');
const mainToolbar = document.getElementById('mainToolbar');

function announce(msg) {
    if (srStatus) srStatus.textContent = msg;
}

// -----------------------------------------------------------------------------
// Toolbar roving tabindex fallback (when native `focusgroup` is unavailable)
// -----------------------------------------------------------------------------
if (mainToolbar && !('focusGroup' in HTMLElement.prototype)) {
    const items = Array.from(mainToolbar.querySelectorAll('button'));
    items.forEach((b, i) => { b.tabIndex = i === 0 ? 0 : -1; });
    mainToolbar.addEventListener('keydown', (e) => {
        if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
        const cur = items.indexOf(document.activeElement);
        if (cur < 0) return;
        e.preventDefault();
        let next = cur;
        if (e.key === 'ArrowRight') next = (cur + 1) % items.length;
        else if (e.key === 'ArrowLeft') next = (cur - 1 + items.length) % items.length;
        else if (e.key === 'Home') next = 0;
        else if (e.key === 'End') next = items.length - 1;
        items[cur].tabIndex = -1;
        items[next].tabIndex = 0;
        items[next].focus();
    });
}

// Popover aria-expanded sync + fallback for browsers without native Popover API
const supportsPopover = 'popover' in HTMLElement.prototype;
function wirePopover(btn, panel) {
    if (!btn || !panel) return;
    if (supportsPopover) {
        panel.addEventListener('toggle', (e) => {
            btn.setAttribute('aria-expanded', e.newState === 'open' ? 'true' : 'false');
        });
    } else {
        btn.addEventListener('click', (e) => {
            e.stopPropagation();
            const open = panel.classList.toggle('is-open');
            btn.setAttribute('aria-expanded', open ? 'true' : 'false');
        });
        document.addEventListener('click', (e) => {
            if (!panel.contains(e.target) && e.target !== btn) {
                panel.classList.remove('is-open');
                btn.setAttribute('aria-expanded', 'false');
            }
        });
    }
}
wirePopover(btnJumpStyle, jumpPopover);
wirePopover(btnTilt, tiltPopover);
wirePopover(btnMore, morePopover);

// -----------------------------------------------------------------------------
// "PHS1" Binary Snapshot Decoder
// -----------------------------------------------------------------------------
function parseSnapshot(buf) {
    if (buf.byteLength < 64) return null;
    const dv = new DataView(buf);
    if (dv.getUint32(0, true) !== kSnapshotMagic) return null;

    const nAgents = dv.getUint32(4, true);
    const nBalls = dv.getUint32(8, true);
    const nEvents = dv.getUint32(12, true);
    const expected = 64 + nAgents * 1216 + nBalls * 36 + nEvents * 32;
    if (buf.byteLength < expected) return null;

    const simTime = dv.getFloat64(16, true);
    const floorFriction = dv.getFloat32(24, true);
    const eqVisualOffsetY = dv.getFloat32(28, true);
    const grav = [dv.getFloat32(32, true), dv.getFloat32(36, true), dv.getFloat32(40, true)];
    const targetActive = dv.getUint32(44, true) !== 0;
    const targetPos = [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)];
    const targetPulse = dv.getFloat32(60, true);

    let off = 64;
    const agents = [];
    for (let i = 0; i < nAgents; ++i) {
        const id = dv.getInt32(off + 0, true);
        const state = dv.getInt32(off + 4, true);
        const archetypeIndex = dv.getInt32(off + 8, true);
        const groundFlags = dv.getInt32(off + 12, true);
        const heightScale = dv.getFloat32(off + 16, true);
        const widthScale = dv.getFloat32(off + 20, true);
        const shirtColor = [dv.getFloat32(off + 32, true), dv.getFloat32(off + 36, true), dv.getFloat32(off + 40, true)];
        const rootPos = [dv.getFloat32(off + 48, true), dv.getFloat32(off + 52, true), dv.getFloat32(off + 56, true)];
        const comPos = [dv.getFloat32(off + 64, true), dv.getFloat32(off + 68, true), dv.getFloat32(off + 72, true)];
        const leftFoot = [dv.getFloat32(off + 80, true), dv.getFloat32(off + 84, true), dv.getFloat32(off + 88, true)];
        const rightFoot = [dv.getFloat32(off + 96, true), dv.getFloat32(off + 100, true), dv.getFloat32(off + 104, true)];
        const chestCenter = [dv.getFloat32(off + 112, true), dv.getFloat32(off + 116, true), dv.getFloat32(off + 120, true)];
        const bones = new Float32Array(buf, off + 128, 256);
        const muscles = new Float32Array(buf, off + 1152, 16);
        agents.push({
            id, state, archetypeIndex,
            leftFootGrounded: (groundFlags & 1) !== 0,
            rightFootGrounded: (groundFlags & 2) !== 0,
            heightScale, widthScale, shirtColor,
            rootPos, comPos, leftFoot, rightFoot, chestCenter,
            bones, muscles,
        });
        off += 1216;
    }

    const balls = [];
    for (let i = 0; i < nBalls; ++i) {
        balls.push({
            id: dv.getInt32(off + 0, true),
            pos: [dv.getFloat32(off + 4, true), dv.getFloat32(off + 8, true), dv.getFloat32(off + 12, true)],
            quat: [dv.getFloat32(off + 16, true), dv.getFloat32(off + 20, true), dv.getFloat32(off + 24, true), dv.getFloat32(off + 28, true)],
            radius: dv.getFloat32(off + 32, true),
        });
        off += 36;
    }

    const events = [];
    for (let i = 0; i < nEvents; ++i) {
        events.push({
            pos: [dv.getFloat32(off + 0, true), dv.getFloat32(off + 4, true), dv.getFloat32(off + 8, true)],
            normal: [dv.getFloat32(off + 12, true), dv.getFloat32(off + 16, true), dv.getFloat32(off + 20, true)],
            impulse: dv.getFloat32(off + 24, true),
            type: dv.getInt32(off + 28, true),
        });
        off += 32;
    }

    return { simTime, floorFriction, eqVisualOffsetY, grav, targetActive, targetPos, targetPulse, agents, balls, events };
}

// -----------------------------------------------------------------------------
// Application State
// -----------------------------------------------------------------------------
let renderer = null;
let ws = null;
let byeSent = false;
let latestSnap = null;
let lastSentLockedId = -999;

const cam = {
    yaw: 0.35,
    pitch: 0.36,
    distance: 6.4,
    target: [0.0, 0.85, 0.0],
};

const settings = {
    locoMode: 0,
    xrayOn: false,
    xmasOn: false,
    nwyrOn: false,
    iceOn: false,
    slowMoHeld: false,
    jumpStyle: -1, // -1=AUTO, 0=HURDLE, 1=VERT, 2=TUCK, 3=BROAD, 4=SPIN
    xrayBlend: 0,
    xmasBlend: 0,
    nwyrBlend: 0,
    iceBlend: 0,
    slowMoBlend: 0,
    lockedAgentId: -1,
    userSelectedAgentId: -1,
    gatherFocusTimer: 0,
    focusDepth: 6.4,
};

let tiltPitchDeg = 0;
let tiltRollDeg = 0;
let lastViewProj = new Float32Array(16);
let fpsCount = 0;
let fpsAccum = 0;
let fpsValue = 60;
let hbTimer = null;

function sendCmd(obj) {
    if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(obj));
    }
}

function sendBye() {
    if (byeSent) return;
    byeSent = true;
    try {
        navigator.sendBeacon('/api/bye', 'bye');
    } catch (_) {}
    if (ws && ws.readyState === WebSocket.OPEN) {
        try { ws.close(1000, 'pagehide'); } catch (_) {}
    }
}

window.addEventListener('pagehide', sendBye);
window.addEventListener('beforeunload', sendBye);

function setLocoMode(m, notify = true) {
    settings.locoMode = clamp(m | 0, 0, 2);
    btnWalk.setAttribute('aria-pressed', settings.locoMode === 0 ? 'true' : 'false');
    btnJog.setAttribute('aria-pressed', settings.locoMode === 1 ? 'true' : 'false');
    btnSpr.setAttribute('aria-pressed', settings.locoMode === 2 ? 'true' : 'false');
    if (notify) {
        sendCmd({ cmd: 'loco', mode: settings.locoMode });
        announce(['WALK モード', 'JOG モード', 'SPR モード'][settings.locoMode]);
    }
}

function setXray(on) {
    settings.xrayOn = Boolean(on);
    btnXray.setAttribute('aria-pressed', settings.xrayOn ? 'true' : 'false');
    announce(settings.xrayOn ? '筋肉・重心ビュー ON' : '筋肉・重心ビュー OFF');
}

function setXmas(on) {
    settings.xmasOn = Boolean(on);
    if (settings.xmasOn && settings.nwyrOn) {
        settings.nwyrOn = false;
        btnNwyr.setAttribute('aria-pressed', 'false');
    }
    btnXmas.setAttribute('aria-pressed', settings.xmasOn ? 'true' : 'false');
    announce(settings.xmasOn ? 'クリスマスモード ON' : 'クリスマスモード OFF');
}

function setNwyr(on) {
    settings.nwyrOn = Boolean(on);
    if (settings.nwyrOn && settings.xmasOn) {
        settings.xmasOn = false;
        btnXmas.setAttribute('aria-pressed', 'false');
    }
    btnNwyr.setAttribute('aria-pressed', settings.nwyrOn ? 'true' : 'false');
    announce(settings.nwyrOn ? 'お正月モード ON' : 'お正月モード OFF');
}

function setIce(on) {
    settings.iceOn = Boolean(on);
    btnIce.setAttribute('aria-pressed', settings.iceOn ? 'true' : 'false');
    sendCmd({ cmd: 'ice', on: settings.iceOn });
    announce(settings.iceOn ? '氷の床 ON' : '氷の床 OFF');
}

function setSlowMo(held) {
    const h = Boolean(held);
    if (settings.slowMoHeld === h) return;
    settings.slowMoHeld = h;
    btnSlow.setAttribute('aria-pressed', h ? 'true' : 'false');
    sendCmd({ cmd: 'slowMo', held: h });
}

function applyTilt(pitchDeg, rollDeg) {
    tiltPitchDeg = clamp(pitchDeg, -kMaxTiltDeg, kMaxTiltDeg);
    tiltRollDeg = clamp(rollDeg, -kMaxTiltDeg, kMaxTiltDeg);
    const nx = tiltRollDeg / kMaxTiltDeg;
    const ny = tiltPitchDeg / kMaxTiltDeg;
    tiltKnob.style.left = `${50 + nx * 42}%`;
    tiltKnob.style.top = `${50 + ny * 42}%`;
    tiltReadout.textContent = `Pitch ${tiltPitchDeg.toFixed(1)}° · Roll ${tiltRollDeg.toFixed(1)}°`;

    // Align tilt gravity in camera-Yaw horizontal frame so leaning feels screen-relative!
    const pRad = (tiltPitchDeg * Math.PI) / 180;
    const rRad = (tiltRollDeg * Math.PI) / 180;
    const g = 9.81;
    const sx = Math.sin(rRad) * g;
    const sz = Math.sin(pRad) * g;
    const gy = -Math.cos(Math.hypot(pRad, rRad)) * g;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const gx = cy * sx - sy * sz;
    const gz = -sy * sx - cy * sz;
    sendCmd({ cmd: 'gravity', x: gx, y: gy, z: gz });
}

function throwBall(spawnOffsetDir, speed = 13.5, spawnHeight = 1.25) {
    if (!latestSnap || latestSnap.agents.length === 0) return;
    const tid = settings.lockedAgentId >= 0 ? settings.lockedAgentId : latestSnap.agents[0].id;
    let chest = [0, 1.15, 0];
    for (const a of latestSnap.agents) {
        if (a.id === tid) { chest = a.chestCenter; break; }
    }
    const dir = v3Normalize(spawnOffsetDir, [Math.sin(cam.yaw), 0, Math.cos(cam.yaw)]);
    const sx = chest[0] + dir[0] * 1.85;
    const sy = spawnHeight;
    const sz = chest[2] + dir[2] * 1.85;
    const velDir = v3Normalize([chest[0] - sx, chest[1] - sy, chest[2] - sz], [0, 0, -1]);
    sendCmd({
        cmd: 'throwBall',
        targetId: tid,
        sx, sy, sz,
        vx: velDir[0] * speed, vy: velDir[1] * speed, vz: velDir[2] * speed,
    });
}

function triggerDeskTapImpulse() {
    const ang = Math.random() * Math.PI * 2;
    const horiz = 3.2 + Math.random() * 1.4;
    sendCmd({
        cmd: 'floorImpulse',
        x: Math.cos(ang) * horiz,
        y: 4.5,
        z: Math.sin(ang) * horiz,
    });
    announce('床衝撃');
}

// -----------------------------------------------------------------------------
// Toolbar & Popover Events
// -----------------------------------------------------------------------------
btnRemove.addEventListener('click', () => sendCmd({ cmd: 'remove' }));
btnSpawn.addEventListener('click', () => sendCmd({ cmd: 'spawn' }));
btnGather.addEventListener('click', () => {
    settings.userSelectedAgentId = -1;
    settings.gatherFocusTimer = 2.0;
    sendCmd({ cmd: 'gather' });
    announce('全員中央へ集合');
});
btnWalk.addEventListener('click', () => setLocoMode(0));
btnJog.addEventListener('click', () => setLocoMode(1));
btnSpr.addEventListener('click', () => setLocoMode(2));
btnXray.addEventListener('click', () => setXray(!settings.xrayOn));
btnXmas.addEventListener('click', () => setXmas(!settings.xmasOn));
btnNwyr.addEventListener('click', () => setNwyr(!settings.nwyrOn));
btnIce.addEventListener('click', () => setIce(!settings.iceOn));
const kJumpStyleNames = { '-1': 'AUTO', '0': 'HURDLE', '1': 'VERT', '2': 'TUCK', '3': 'BROAD', '4': 'SPIN' };

function setJumpStyle(s) {
    const val = (s >= -1 && s <= 4) ? (s | 0) : -1;
    settings.jumpStyle = val;
    if (jumpStyleLabel) jumpStyleLabel.textContent = kJumpStyleNames[String(val)] || 'AUTO';
    document.querySelectorAll('.jump-opt').forEach((b) => {
        b.setAttribute('aria-pressed', Number(b.dataset.jstyle) === val ? 'true' : 'false');
    });
}

function triggerJump(styleOverride = null) {
    if (!latestSnap || latestSnap.agents.length === 0) return;
    const tid = settings.lockedAgentId >= 0 ? settings.lockedAgentId : latestSnap.agents[0].id;
    const st = (styleOverride !== null) ? styleOverride : settings.jumpStyle;
    sendCmd({ cmd: 'jump', targetId: tid, style: st });
    announce(`ジャンプ (${kJumpStyleNames[String(st)] || 'AUTO'})`);
}

btnJump.addEventListener('click', () => triggerJump());
document.querySelectorAll('.jump-opt').forEach((b) => {
    b.addEventListener('click', () => {
        const st = Number(b.dataset.jstyle);
        setJumpStyle(st);
        triggerJump(st);
        if (supportsPopover && jumpPopover.hidePopover) jumpPopover.hidePopover();
        else jumpPopover.classList.remove('is-open');
    });
});
btnBall.addEventListener('click', () => throwBall([Math.sin(cam.yaw), 0, Math.cos(cam.yaw)], 13.5, 1.25));
btnImp.addEventListener('click', triggerDeskTapImpulse);

btnSlow.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    btnSlow.setPointerCapture(e.pointerId);
    setSlowMo(true);
});
btnSlow.addEventListener('pointerup', () => setSlowMo(false));
btnSlow.addEventListener('pointercancel', () => setSlowMo(false));
btnSlow.addEventListener('lostpointercapture', () => setSlowMo(false));

btnReset.addEventListener('click', () => {
    settings.userSelectedAgentId = -1;
    setLocoMode(0, false);
    setIce(false);
    applyTilt(0, 0);
    setSlowMo(false);
    sendCmd({ cmd: 'reset' });
    if (supportsPopover && morePopover.hidePopover) morePopover.hidePopover();
    else morePopover.classList.remove('is-open');
    announce('リセットしました');
});

// Tilt Drag Pad
let tiltDragging = false;
function updateTiltFromPointer(e) {
    const r = tiltPad.getBoundingClientRect();
    const nx = clamp(((e.clientX - r.left) / r.width - 0.5) * 2.0, -1, 1);
    const ny = clamp(((e.clientY - r.top) / r.height - 0.5) * 2.0, -1, 1);
    const len = Math.hypot(nx, ny);
    const cx = len > 1 ? nx / len : nx;
    const cy = len > 1 ? ny / len : ny;
    applyTilt(cy * kMaxTiltDeg, cx * kMaxTiltDeg);
}
tiltPad.addEventListener('pointerdown', (e) => {
    tiltDragging = true;
    tiltPad.setPointerCapture(e.pointerId);
    updateTiltFromPointer(e);
});
tiltPad.addEventListener('pointermove', (e) => {
    if (tiltDragging) updateTiltFromPointer(e);
});
const endTiltDrag = () => { tiltDragging = false; };
tiltPad.addEventListener('pointerup', endTiltDrag);
tiltPad.addEventListener('pointercancel', endTiltDrag);
document.getElementById('btnTiltReset').addEventListener('click', () => applyTilt(0, 0));

// -----------------------------------------------------------------------------
// Canvas Pointer Controls (PC-Ergonomic!)
// -----------------------------------------------------------------------------
let dragState = null;

canvas.addEventListener('contextmenu', (e) => e.preventDefault());

canvas.addEventListener('pointerdown', (e) => {
    if (e.button === 1 || e.button === 2) {
        dragState = {
            mode: 'orbit',
            pointerId: e.pointerId,
            lastX: e.clientX,
            lastY: e.clientY,
        };
        canvas.classList.add('orbiting');
        canvas.setPointerCapture(e.pointerId);
    } else if (e.button === 0) {
        dragState = {
            mode: 'left',
            pointerId: e.pointerId,
            startX: e.clientX,
            startY: e.clientY,
            startTime: performance.now(),
            lastX: e.clientX,
            lastY: e.clientY,
        };
        canvas.setPointerCapture(e.pointerId);
    }
});

canvas.addEventListener('pointermove', (e) => {
    if (!dragState || e.pointerId !== dragState.pointerId) return;
    if (dragState.mode === 'orbit') {
        const dx = e.clientX - dragState.lastX;
        const dy = e.clientY - dragState.lastY;
        dragState.lastX = e.clientX;
        dragState.lastY = e.clientY;
        cam.yaw -= dx * 0.0065;
        cam.pitch = clamp(cam.pitch + dy * 0.0055, 0.08, 1.32);
    } else {
        dragState.lastX = e.clientX;
        dragState.lastY = e.clientY;
    }
});

function handleLeftRelease(startX, startY, endX, endY, dtMs) {
    if (!latestSnap || !renderer) return;
    const dx = endX - startX;
    const dy = endY - startY;
    const dist = Math.hypot(dx, dy);

    if (dist < 10) {
        // Click: pick agent chest first, otherwise set ground target beacon
        const rect = canvas.getBoundingClientRect();
        const normX = (endX - rect.left) / Math.max(rect.width, 1);
        const normY = (endY - rect.top) / Math.max(rect.height, 1);
        let picked = -1;
        let bestD2 = 0.085 * 0.085;
        for (const a of latestSnap.agents) {
            const clip = m4TransformVec4(lastViewProj, [a.chestCenter[0], a.chestCenter[1], a.chestCenter[2], 1.0]);
            if (clip[3] <= 0.1) continue;
            const sx = (clip[0] / clip[3]) * 0.5 + 0.5;
            const sy = 0.5 - (clip[1] / clip[3]) * 0.5;
            const d2 = (sx - normX) * (sx - normX) + (sy - normY) * (sy - normY);
            if (d2 < bestD2) { bestD2 = d2; picked = a.id; }
        }
        if (picked >= 0) {
            settings.userSelectedAgentId = picked;
            settings.lockedAgentId = picked;
            sendCmd({ cmd: 'select', agentId: picked });
            announce(`人物 #${picked} を選択`);
        } else {
            const hit = renderer.screenToGround(normX, normY, lastViewProj);
            if (hit) {
                sendCmd({ cmd: 'target', x: hit[0], z: hit[2] });
            }
        }
    } else {
        // Flick / drag: throw ball from opposite of drag motion so throwing forward feels natural!
        const speedPxMs = dist / Math.max(dtMs, 16);
        const speed = clamp(5.0 + speedPxMs * 6.8, 5.0, 25.0);
        const ndx = -dx / dist;
        const ndy = dy / dist;
        const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
        const worldRight = [cy, 0, -sy];
        const worldFwd = [-sy, 0, -cy];
        const spawnDir = [
            worldRight[0] * ndx + worldFwd[0] * ndy,
            0,
            worldRight[2] * ndx + worldFwd[2] * ndy,
        ];
        throwBall(spawnDir, speed, 1.15 + clamp(-dy * 0.001, -0.15, 0.25));
    }
}

function endPointer(e) {
    if (!dragState || e.pointerId !== dragState.pointerId) return;
    if (dragState.mode === 'left' && e.type === 'pointerup') {
        handleLeftRelease(dragState.startX, dragState.startY, e.clientX, e.clientY, performance.now() - dragState.startTime);
    }
    canvas.classList.remove('orbiting');
    dragState = null;
}

canvas.addEventListener('pointerup', endPointer);
canvas.addEventListener('pointercancel', endPointer);

canvas.addEventListener('wheel', (e) => {
    e.preventDefault();
    cam.distance = clamp(cam.distance + e.deltaY * 0.0045, 2.2, 16.0);
}, { passive: false });

// -----------------------------------------------------------------------------
// Keyboard Shortcuts
// -----------------------------------------------------------------------------
window.addEventListener('keydown', (e) => {
    if (e.target && (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA')) return;
    if (e.key === 'Shift') {
        setSlowMo(true);
        return;
    }
    if (e.repeat) return;
    switch (e.key.toLowerCase()) {
    case ' ':
        e.preventDefault();
        throwBall([Math.sin(cam.yaw), 0, Math.cos(cam.yaw)], 13.5, 1.25);
        break;
    case '1': setLocoMode(0); break;
    case '2': setLocoMode(1); break;
    case '3': setLocoMode(2); break;
    case 'j': triggerJump(); break;
    case 'g': btnGather.click(); break;
    case 'x': setXray(!settings.xrayOn); break;
    case 'c': setXmas(!settings.xmasOn); break;
    case 'n': setNwyr(!settings.nwyrOn); break;
    case 'i': setIce(!settings.iceOn); break;
    case 'f': triggerDeskTapImpulse(); break;
    case '+':
    case '=': sendCmd({ cmd: 'spawn' }); break;
    case '-':
    case '_': sendCmd({ cmd: 'remove' }); break;
    case 'r': btnReset.click(); break;
    default: break;
    }
});

window.addEventListener('keyup', (e) => {
    if (e.key === 'Shift') setSlowMo(false);
});
window.addEventListener('blur', () => setSlowMo(false));

// -----------------------------------------------------------------------------
// Resize handling
// -----------------------------------------------------------------------------
function handleResize() {
    if (!renderer) return;
    renderer.resize(window.innerWidth, window.innerHeight, window.devicePixelRatio || 1);
}
window.addEventListener('resize', handleResize);

// -----------------------------------------------------------------------------
// WebSocket Connection
// -----------------------------------------------------------------------------
function showError(title, text) {
    loadingOverlay.classList.add('hidden');
    errorTitle.textContent = title;
    errorText.textContent = text;
    errorOverlay.classList.remove('hidden');
    connDot.classList.remove('live');
}

function connectWS() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.binaryType = 'arraybuffer';

    ws.addEventListener('open', () => {
        connDot.classList.add('live');
        hudMeta.textContent = '接続完了';
        if (hbTimer) clearInterval(hbTimer);
        hbTimer = setInterval(() => sendCmd({ cmd: 'hb' }), 1000);
    });

    ws.addEventListener('message', (ev) => {
        if (!(ev.data instanceof ArrayBuffer)) return;
        const snap = parseSnapshot(ev.data);
        if (!snap) return;
        latestSnap = snap;
        if (renderer && snap.events.length > 0) {
            renderer.emitParticles(snap.events);
        }
        agentCountEl.textContent = String(snap.agents.length);
        if (!loadingOverlay.classList.contains('hidden') && renderer && renderer.ready) {
            loadingOverlay.classList.add('hidden');
        }
    });

    ws.addEventListener('close', () => {
        if (hbTimer) { clearInterval(hbTimer); hbTimer = null; }
        connDot.classList.remove('live');
        if (!byeSent) {
            showError('サーバー接続が切断されました', 'ウィンドウを閉じて、run_physhuman_pc.bat から再起動してください。');
        }
    });

    ws.addEventListener('error', () => {
        if (!byeSent) {
            hudMeta.textContent = '接続エラー';
        }
    });
}

// -----------------------------------------------------------------------------
// Main Render Loop (exact camera tracking & blending from Android main.cpp)
// -----------------------------------------------------------------------------
let prevTs = performance.now();

function frameLoop(now) {
    requestAnimationFrame(frameLoop);
    const rawDt = clamp((now - prevTs) * 0.001, 0.001, 0.05);
    prevTs = now;

    if (!renderer || !renderer.ready || !latestSnap) return;

    const snap = latestSnap;
    settings.xrayBlend = lerp(settings.xrayBlend, settings.xrayOn ? 1 : 0, clamp(rawDt * 8.0, 0, 1));
    settings.xmasBlend = lerp(settings.xmasBlend, settings.xmasOn ? 1 : 0, clamp(rawDt * 4.5, 0, 1));
    settings.nwyrBlend = lerp(settings.nwyrBlend, settings.nwyrOn ? 1 : 0, clamp(rawDt * 4.5, 0, 1));
    settings.iceBlend = lerp(settings.iceBlend, settings.iceOn ? 1 : 0, clamp(rawDt * 5.0, 0, 1));
    settings.slowMoBlend = lerp(settings.slowMoBlend, settings.slowMoHeld ? 1 : 0, clamp(rawDt * 12.0, 0, 1));

    // Smooth camera focus tracking
    if (settings.gatherFocusTimer > 0) settings.gatherFocusTimer = Math.max(0, settings.gatherFocusTimer - rawDt);
    let desired = [0, 0.85, 0];
    let trackedSelected = false;
    const selClamp = settings.locoMode === 2 ? 5.2 : (settings.locoMode === 1 ? 3.6 : 2.8);
    const grpClamp = settings.locoMode === 2 ? 4.4 : (settings.locoMode === 1 ? 3.0 : 2.0);
    if (settings.userSelectedAgentId >= 0) {
        for (const a of snap.agents) {
            if (a.id === settings.userSelectedAgentId) {
                desired = [
                    clamp(a.rootPos[0], -selClamp, selClamp),
                    clamp(a.rootPos[1], 0.55, 1.05),
                    clamp(a.rootPos[2], -selClamp, selClamp),
                ];
                trackedSelected = true;
                break;
            }
        }
    }
    if (!trackedSelected && settings.gatherFocusTimer <= 0 && snap.agents.length > 0) {
        let sx = 0, sz = 0;
        for (const a of snap.agents) { sx += a.rootPos[0]; sz += a.rootPos[2]; }
        const invN = 1 / snap.agents.length;
        desired = [clamp(sx * invN, -grpClamp, grpClamp), 0.85, clamp(sz * invN, -grpClamp, grpClamp)];
    }
    const followAlpha = clamp(rawDt * (trackedSelected ? 3.8 : 2.0), 0, 1);
    cam.target[0] = lerp(cam.target[0], desired[0], followAlpha);
    cam.target[1] = lerp(cam.target[1], desired[1], followAlpha);
    cam.target[2] = lerp(cam.target[2], desired[2], followAlpha);

    const camPos = [
        cam.target[0] + Math.sin(cam.yaw) * Math.cos(cam.pitch) * cam.distance,
        cam.target[1] + Math.sin(cam.pitch) * cam.distance,
        cam.target[2] + Math.cos(cam.yaw) * Math.cos(cam.pitch) * cam.distance,
    ];
    const aspect = renderer.width / Math.max(renderer.height, 1);
    const fovDeg = aspect < 1.0 ? 62.0 : 48.0;
    const proj = m4Perspective((fovDeg * Math.PI) / 180, aspect, 0.1, 60.0);
    const view = m4LookAt(camPos, cam.target, [0, 1, 0]);
    lastViewProj = m4Mul(proj, view);

    // Lock-on selection
    let selectedAlive = false;
    if (settings.userSelectedAgentId >= 0) {
        selectedAlive = snap.agents.some((a) => a.id === settings.userSelectedAgentId);
    }
    settings.lockedAgentId = selectedAlive
        ? settings.userSelectedAgentId
        : renderer.findLockedAgent(snap, lastViewProj);
    if (settings.lockedAgentId !== lastSentLockedId) {
        sendCmd({ cmd: 'select', agentId: settings.lockedAgentId });
        lastSentLockedId = settings.lockedAgentId;
    }
    settings.focusDepth = cam.distance;

    const renderDt = rawDt * (settings.slowMoHeld ? 0.25 : 1.0);
    renderer.renderFrame(snap, camPos, cam.target, lastViewProj, settings, renderDt);

    // Lightweight FPS / HUD update (4 Hz)
    fpsCount++;
    fpsAccum += rawDt;
    if (fpsAccum >= 0.25) {
        fpsValue = Math.round(fpsCount / fpsAccum);
        fpsCount = 0;
        fpsAccum = 0;
        const locked = snap.agents.find((a) => a.id === settings.lockedAgentId) || snap.agents[0];
        const stName = locked ? (kStateNames[locked.state] || 'RUN') : '-';
        hudMeta.textContent = `${snap.agents.length}体 · ${fpsValue} FPS · ${stName}`;
    }
}

// -----------------------------------------------------------------------------
// Bootstrap
// -----------------------------------------------------------------------------
async function init() {
    try {
        renderer = new PhyshumanRenderer(canvas);
        handleResize();
        await renderer.loadAssets((msg) => { loadingText.textContent = msg; });
        loadingText.textContent = '物理サーバーへ接続中...';
        connectWS();
        requestAnimationFrame(frameLoop);
    } catch (err) {
        console.error(err);
        showError('初期化に失敗しました', err.message || String(err));
    }
}

init();
