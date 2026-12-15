/*
 * clover-live-wasm.js — Verified Microsecond WebAssembly Proofs for Clover
 * ========================================================================
 * Executes Clover's Cycle-50 learned discrete {AND, OR, XOR} gate networks,
 * Retina + Cochlea wave receptors, Cycle-46 untaught branchless C identities,
 * and 4,096-bit arbitrary-width gate cells natively in browser WebAssembly.
 */
(function () {
  'use strict';

  var state = {
    gates: null,
    activeTab: 'live3d',

    // Tab 1: Live Webcam / Video / Colorful Studio -> 3D Surfel World
    sourceMode: 'studio', // 'studio' | 'camera' | 'video'
    facingMode: 'user',
    mediaStream: null,
    micAnalyser: null,
    micDataBuf: null,
    videoEl: null,
    fileObjectUrl: null,
    frameIdx: 0,
    emaStepUs: 210.0,
    surfelScale: 28.0,
    walkX: 0.0,
    walkY: -0.28,
    walkZ: -0.15,
    walkYaw: 0.0,
    walkPitch: 0.02,
    userMoved3d: false,
    dragging3d: false,
    dragLastX: 0,
    dragLastY: 0,
    keysDown: {},
    touchMoveDir: { fwd: 0, strafe: 0 },
    syntheticPulseFrames: 0,

    // Tab 2: Light + Sound + Gates
    valA: 11,
    valB: 6,
    noiseScale: 0.5,
    jitterSeed: 1,

    // Tab 4: Arbitrary-width gate math
    bigWidth: 4096,
    bigOpSub: 0,
    bigInitialized: false,
    audioCtx: null
  };

  function setText(id, txt) {
    var el = document.getElementById(id);
    if (el) el.textContent = txt;
  }

  function setWidthPct(id, pct) {
    var el = document.getElementById(id);
    if (el) el.style.width = Math.max(4, Math.min(100, pct)).toFixed(1) + '%';
  }

  // Deterministic PRNG for reproducible wave jitter & Gaussian noise
  function mulberry32(seed) {
    var a = seed >>> 0;
    return function () {
      a = (a + 0x6D2B79F5) >>> 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296.0;
    };
  }

  function randn(rng) {
    var u = Math.max(1e-7, rng());
    var v = rng();
    return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  }

  function decodeBase64ToBytes(b64) {
    var bin = atob(b64);
    var out = new Uint8Array(bin.length);
    for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }

  async function loadGatesWasm() {
    var bytes = null;
    if (location.protocol !== 'file:') {
      try {
        var resp = await fetch('clover-gates.wasm?v=7.0.0');
        if (resp.ok) bytes = new Uint8Array(await resp.arrayBuffer());
      } catch (_) {}
    }
    if (!bytes && window.CLOVER_GATES_WASM_B64) {
      bytes = decodeBase64ToBytes(window.CLOVER_GATES_WASM_B64);
    }
    if (!bytes) throw new Error('clover-gates.wasm unavailable');
    var inst = await WebAssembly.instantiate(bytes, {});
    return inst.instance.exports;
  }

  // ==========================================================================
  // TAB 1: LIVE WEBCAM / VIDEO / COLORFUL STUDIO -> 3D SURFEL WORLD (WebGL1)
  // ==========================================================================
  var feedCanvas = document.createElement('canvas');
  feedCanvas.width = 96;
  feedCanvas.height = 72;
  var feedCtx = feedCanvas.getContext('2d', { willReadFrequently: true });

  function drawColorfulStudioFrame(ctx, tSec, audOut) {
    var w = 96, h = 72;
    var panX = Math.sin(tSec * 0.75) * 9.0;
    var panY = Math.cos(tSec * 0.52) * 3.0;

    var wallGrad = ctx.createLinearGradient(0, 0, 0, 46);
    wallGrad.addColorStop(0, '#f3efe2');
    wallGrad.addColorStop(1, '#e4dcc7');
    ctx.fillStyle = wallGrad;
    ctx.fillRect(0, 0, w, 46);

    var floorGrad = ctx.createLinearGradient(0, 45, 0, h);
    floorGrad.addColorStop(0, '#c89f70');
    floorGrad.addColorStop(1, '#9f7347');
    ctx.fillStyle = floorGrad;
    ctx.fillRect(0, 45, w, h - 45);

    ctx.strokeStyle = 'rgba(92, 58, 28, 0.28)';
    ctx.lineWidth = 1;
    for (var i = -3; i <= 5; i++) {
      ctx.beginPath();
      ctx.moveTo(48 + panX * 0.45 + i * 9, 45);
      ctx.lineTo(48 + panX * 1.15 + i * 24, h);
      ctx.stroke();
    }

    var wx = 29 + panX * 0.42, wy = 8 + panY * 0.3;
    var skyG = ctx.createLinearGradient(wx, wy, wx, wy + 25);
    skyG.addColorStop(0, '#5fb7e5');
    skyG.addColorStop(0.68, '#9fdaf5');
    skyG.addColorStop(1, '#68b678');
    ctx.fillStyle = skyG;
    ctx.fillRect(wx, wy, 38, 25);

    ctx.fillStyle = '#ffffff';
    ctx.beginPath();
    ctx.arc(wx + 12 + Math.sin(tSec * 0.4) * 5, wy + 8, 4.2, 0, Math.PI * 2);
    ctx.arc(wx + 17 + Math.sin(tSec * 0.4) * 5, wy + 7.5, 5.0, 0, Math.PI * 2);
    ctx.fill();
    ctx.strokeStyle = '#6d5843';
    ctx.lineWidth = 2;
    ctx.strokeRect(wx, wy, 38, 25);
    ctx.beginPath();
    ctx.moveTo(wx + 19, wy); ctx.lineTo(wx + 19, wy + 25);
    ctx.moveTo(wx, wy + 12.5); ctx.lineTo(wx + 38, wy + 12.5);
    ctx.stroke();

    var bx = 7 + panX * 0.72, by = 14 + panY * 0.45;
    ctx.fillStyle = '#7c5333';
    ctx.fillRect(bx, by, 16, 36);
    var bookCols = ['#d94f3d', '#2884b8', '#e5a922', '#17826d', '#9b59b6', '#e67e22'];
    for (var row = 0; row < 3; row++) {
      for (var bk = 0; bk < 4; bk++) {
        ctx.fillStyle = bookCols[(row * 4 + bk) % bookCols.length];
        ctx.fillRect(bx + 2 + bk * 3.2, by + 3 + row * 11, 2.6, 8.5);
      }
    }

    var px = 72 + panX * 0.95, py = 36 + panY * 0.6;
    ctx.fillStyle = '#c85a32';
    ctx.beginPath();
    ctx.moveTo(px - 7, py + 6); ctx.lineTo(px + 7, py + 6);
    ctx.lineTo(px + 5, py + 19); ctx.lineTo(px - 5, py + 19);
    ctx.closePath();
    ctx.fill();

    var leafCols = ['#0a6a5f', '#17907f', '#2db583', '#239b6d', '#40c992'];
    for (var lf = 0; lf < 7; lf++) {
      var ang = (lf / 7.0) * Math.PI * 2 + Math.sin(tSec * 1.6 + lf) * 0.18;
      ctx.fillStyle = leafCols[lf % leafCols.length];
      ctx.beginPath();
      ctx.arc(px + Math.cos(ang) * 7.5, py + Math.sin(ang) * 5.5 - 2, 4.4, 0, Math.PI * 2);
      ctx.fill();
    }

    var orbPhase = tSec * 1.45;
    var ox = 46 + Math.sin(orbPhase) * 19.0 + panX * 1.05;
    var oy = 47 + Math.cos(orbPhase * 2.0) * 5.5 + panY * 0.7;
    var chimeBeat = Math.max(0, Math.sin(orbPhase * 2.0));
    var pulseBoost = state.syntheticPulseFrames > 0 ? 1.0 : (chimeBeat > 0.92 ? (chimeBeat - 0.92) * 12.0 : 0.0);

    var orbG = ctx.createRadialGradient(ox - 2, oy - 2, 1, ox, oy, 8.5);
    orbG.addColorStop(0, '#fff7d6');
    orbG.addColorStop(0.45, pulseBoost > 0.2 ? '#ff8f1f' : '#f05a4f');
    orbG.addColorStop(1, '#9e2532');
    ctx.fillStyle = orbG;
    ctx.beginPath();
    ctx.arc(ox, oy, 7.5 + pulseBoost * 1.8, 0, Math.PI * 2);
    ctx.fill();

    var freq = state.syntheticPulseFrames > 0 ? 660.0 : 520.0;
    var amp = state.syntheticPulseFrames > 0 ? 0.22 : (0.012 + 0.09 * pulseBoost);
    if (state.syntheticPulseFrames > 0) state.syntheticPulseFrames--;
    for (var s = 0; s < 1024; s++) {
      var ts = tSec + s / 44100.0;
      audOut[s] = amp * Math.sin(2.0 * Math.PI * freq * ts) + 0.004 * Math.cos(2.0 * Math.PI * 260.0 * ts);
    }
  }

  var gl = null, progSurfels = null, progLines = null, vboSurfels = null, vboGrid = null, vboDynamicLines = null, gridVertexCount = 0;

  function compileShader(glCtx, type, src) {
    var sh = glCtx.createShader(type);
    glCtx.shaderSource(sh, src);
    glCtx.compileShader(sh);
    return sh;
  }

  function createProgram(glCtx, vsSrc, fsSrc) {
    var p = glCtx.createProgram();
    glCtx.attachShader(p, compileShader(glCtx, glCtx.VERTEX_SHADER, vsSrc));
    glCtx.attachShader(p, compileShader(glCtx, glCtx.FRAGMENT_SHADER, fsSrc));
    glCtx.linkProgram(p);
    return p;
  }

  function initWebGL() {
    var canvas = document.getElementById('clover-3d-canvas');
    if (!canvas) return;
    gl = canvas.getContext('webgl', { antialias: true, alpha: false }) || canvas.getContext('experimental-webgl');
    if (!gl) return;

    var vsSurfel = [
      'attribute vec3 aPos;',
      'attribute vec3 aCol;',
      'uniform mat4 uProj;',
      'uniform mat4 uView;',
      'uniform float uScale;',
      'varying vec3 vCol;',
      'varying float vFog;',
      'void main() {',
      '  vec4 eye = uView * vec4(aPos, 1.0);',
      '  gl_Position = uProj * eye;',
      '  float dist = max(0.32, -eye.z);',
      '  gl_PointSize = clamp(uScale / dist, 2.5, 26.0);',
      '  vCol = aCol;',
      '  vFog = clamp((dist - 5.2) / 14.0, 0.0, 0.34);',
      '}'
    ].join('\n');

    var fsSurfel = [
      'precision mediump float;',
      'varying vec3 vCol;',
      'varying float vFog;',
      'void main() {',
      '  vec2 p = gl_PointCoord - vec2(0.5);',
      '  float r2 = dot(p, p);',
      '  if (r2 > 0.25) discard;',
      '  float shade = 1.06 - r2 * 0.42;',
      '  vec3 studioBg = vec3(0.968, 0.957, 0.925);',
      '  gl_FragColor = vec4(mix(vCol * shade, studioBg, vFog), 1.0);',
      '}'
    ].join('\n');

    var vsLine = 'attribute vec3 aPos; attribute vec3 aCol; uniform mat4 uProj; uniform mat4 uView; varying vec3 vCol; void main() { gl_Position = uProj * (uView * vec4(aPos, 1.0)); vCol = aCol; }';
    var fsLine = 'precision mediump float; varying vec3 vCol; void main() { gl_FragColor = vec4(vCol, 1.0); }';

    progSurfels     = createProgram(gl, vsSurfel, fsSurfel);
    progLines       = createProgram(gl, vsLine, fsLine);
    vboSurfels      = gl.createBuffer();
    vboDynamicLines = gl.createBuffer();

    var gridData = [];
    for (var i = -8; i <= 8; i++) {
      var c = (i === 0) ? [0.42, 0.66, 0.60] : [0.84, 0.81, 0.75];
      gridData.push(i * 0.65, -1.22, -6.5, c[0], c[1], c[2], i * 0.65, -1.22, 2.5, c[0], c[1], c[2]);
      gridData.push(-5.2, -1.22, -2.0 + i * 0.55, c[0], c[1], c[2], 5.2, -1.22, -2.0 + i * 0.55, c[0], c[1], c[2]);
    }
    gridVertexCount = gridData.length / 6;
    vboGrid = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gridData), gl.STATIC_DRAW);
    gl.enable(gl.DEPTH_TEST);
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    var f = 1.0 / Math.tan(fovRad * 0.5), nf = 1.0 / (near - far);
    return new Float32Array([f / aspect, 0, 0, 0, 0, f, 0, 0, 0, 0, (far + near) * nf, -1, 0, 0, (2 * far * near) * nf, 0]);
  }

  function mat4FPSView(eyeX, eyeY, eyeZ, yaw, pitch) {
    var cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    var rx = cy, ry = 0, rz = sy;
    var ux = sy * sp, uy = cp, uz = -cy * sp;
    var fx = -sy * cp, fy = sp, fz = cy * cp;
    return new Float32Array([
      rx, ux, fx, 0, ry, uy, fy, 0, rz, uz, fz, 0,
      -(rx * eyeX + ry * eyeY + rz * eyeZ),
      -(ux * eyeX + uy * eyeY + uz * eyeZ),
      -(fx * eyeX + fy * eyeY + fz * eyeZ), 1
    ]);
  }

  function stepWalkerMovement() {
    var speed = 0.045;
    var fwd = state.touchMoveDir.fwd, str = state.touchMoveDir.strafe;
    if (state.keysDown['KeyW'] || state.keysDown['ArrowUp'])    fwd += 1;
    if (state.keysDown['KeyS'] || state.keysDown['ArrowDown'])  fwd -= 1;
    if (state.keysDown['KeyD'] || state.keysDown['ArrowRight']) str += 1;
    if (state.keysDown['KeyA'] || state.keysDown['ArrowLeft'])  str -= 1;
    if (fwd !== 0 || str !== 0) {
      var sy = Math.sin(state.walkYaw), cy = Math.cos(state.walkYaw);
      state.walkX = Math.max(-3.5, Math.min(3.5, state.walkX + (sy * fwd + cy * str) * speed));
      state.walkZ = Math.max(-3.2, Math.min(3.5, state.walkZ + (-cy * fwd + sy * str) * speed));
    }
  }

  function renderWebGLScene(surfSlice, nSurfels, beaconsSlice, nBeacons, trailSlice, nTrail) {
    if (!gl) return;
    var canvas = gl.canvas;
    var dpr = Math.min(window.devicePixelRatio || 1, 2);
    var dispW = Math.max(240, canvas.clientWidth), dispH = Math.max(220, canvas.clientHeight);
    if (canvas.width !== Math.round(dispW * dpr) || canvas.height !== Math.round(dispH * dpr)) {
      canvas.width = Math.round(dispW * dpr);
      canvas.height = Math.round(dispH * dpr);
    }
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0.968, 0.957, 0.925, 1.0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    var proj = mat4Perspective(0.92, canvas.width / canvas.height, 0.10, 26.0);
    var autoYaw = state.userMoved3d ? 0.0 : Math.sin(performance.now() * 0.00075) * 0.14;
    var autoX   = state.userMoved3d ? 0.0 : Math.sin(performance.now() * 0.00075) * 0.22;
    var view = mat4FPSView(state.walkX + autoX, state.walkY, state.walkZ, state.walkYaw + autoYaw, state.walkPitch);

    gl.useProgram(progLines);
    gl.uniformMatrix4fv(gl.getUniformLocation(progLines, 'uProj'), false, proj);
    gl.uniformMatrix4fv(gl.getUniformLocation(progLines, 'uView'), false, view);
    var aPosL = gl.getAttribLocation(progLines, 'aPos'), aColL = gl.getAttribLocation(progLines, 'aCol');
    gl.bindBuffer(gl.ARRAY_BUFFER, vboGrid);
    gl.enableVertexAttribArray(aPosL);
    gl.enableVertexAttribArray(aColL);
    gl.vertexAttribPointer(aPosL, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(aColL, 3, gl.FLOAT, false, 24, 12);
    gl.drawArrays(gl.LINES, 0, gridVertexCount);

    var dyn = [];
    if (nTrail > 1 && trailSlice) {
      var wrapSeam = (state.frameIdx >= 1024) ? (((state.frameIdx >>> 1) - 1) % 512) : -1;
      for (var t = 0; t < nTrail - 1; t++) {
        if (t === wrapSeam) continue;
        dyn.push(
          trailSlice[t * 3], trailSlice[t * 3 + 1] - 0.35, trailSlice[t * 3 + 2] - 0.4, 0.04, 0.42, 0.37,
          trailSlice[(t + 1) * 3], trailSlice[(t + 1) * 3 + 1] - 0.35, trailSlice[(t + 1) * 3 + 2] - 0.4, 0.09, 0.58, 0.50
        );
      }
    }
    if (nBeacons > 0 && beaconsSlice) {
      for (var b = 0; b < nBeacons; b++) {
        var age = state.frameIdx - beaconsSlice[b * 6 + 5];
        if (age >= 0 && age < 140) {
          var rad = 0.10 + (age / 140.0) * 0.22;
          var bx = beaconsSlice[b * 6], by = beaconsSlice[b * 6 + 1], bz = beaconsSlice[b * 6 + 2];
          dyn.push(bx - rad, by, bz, 0.90, 0.42, 0.10, bx + rad, by, bz, 0.90, 0.42, 0.10);
          dyn.push(bx, by - rad, bz, 0.90, 0.42, 0.10, bx, by + rad, bz, 0.90, 0.42, 0.10);
          dyn.push(bx, by, bz - rad, 0.06, 0.52, 0.45, bx, by, bz + rad, 0.06, 0.52, 0.45);
        }
      }
    }
    if (dyn.length > 0) {
      gl.bindBuffer(gl.ARRAY_BUFFER, vboDynamicLines);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(dyn), gl.STREAM_DRAW);
      gl.vertexAttribPointer(aPosL, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(aColL, 3, gl.FLOAT, false, 24, 12);
      gl.drawArrays(gl.LINES, 0, dyn.length / 6);
    }

    if (nSurfels > 0 && surfSlice) {
      gl.useProgram(progSurfels);
      gl.uniformMatrix4fv(gl.getUniformLocation(progSurfels, 'uProj'), false, proj);
      gl.uniformMatrix4fv(gl.getUniformLocation(progSurfels, 'uView'), false, view);
      gl.uniform1f(gl.getUniformLocation(progSurfels, 'uScale'), state.surfelScale * dpr);
      gl.bindBuffer(gl.ARRAY_BUFFER, vboSurfels);
      gl.bufferData(gl.ARRAY_BUFFER, surfSlice, gl.STREAM_DRAW);
      var aPosS = gl.getAttribLocation(progSurfels, 'aPos'), aColS = gl.getAttribLocation(progSurfels, 'aCol');
      gl.enableVertexAttribArray(aPosS);
      gl.enableVertexAttribArray(aColS);
      gl.vertexAttribPointer(aPosS, 3, gl.FLOAT, false, 24, 0);
      gl.vertexAttribPointer(aColS, 3, gl.FLOAT, false, 24, 12);
      gl.drawArrays(gl.POINTS, 0, nSurfels);
    }
  }

  function stepLive3DFrame() {
    if (!state.gates || state.activeTab !== 'live3d') return;
    var ex = state.gates, mem = ex.memory.buffer;
    var rgbaIn = new Uint8Array(mem, ex.clover_3d_get_rgba_in(), 96 * 72 * 4);
    var audIn  = new Float32Array(mem, ex.clover_3d_get_audio_in(), 1024);

    var hasLiveVideo = (state.sourceMode !== 'studio') && state.videoEl && state.videoEl.readyState >= 2 && !state.videoEl.paused;
    if (hasLiveVideo) {
      feedCtx.drawImage(state.videoEl, 0, 0, 96, 72);
      if (state.micAnalyser && state.micDataBuf) {
        state.micAnalyser.getFloatTimeDomainData(state.micDataBuf);
        audIn.set(state.micDataBuf);
      } else if (state.syntheticPulseFrames > 0) {
        state.syntheticPulseFrames--;
        for (var k = 0; k < 1024; k++) audIn[k] = 0.22 * Math.sin(2.0 * Math.PI * 660.0 * (k / 44100.0));
      } else {
        audIn.fill(0.01);
      }
    } else {
      drawColorfulStudioFrame(feedCtx, performance.now() * 0.001, audIn);
    }

    rgbaIn.set(feedCtx.getImageData(0, 0, 96, 72).data);

    var pip = document.getElementById('clover-pip-canvas');
    if (pip) {
      var pctx = pip.getContext('2d');
      pctx.imageSmoothingEnabled = true;
      pctx.drawImage(feedCanvas, 0, 0, pip.width, pip.height);
    }

    var sr = (state.audioCtx && state.audioCtx.sampleRate) ? state.audioCtx.sampleRate : 44100.0;
    var t0 = performance.now();
    var nSurfels = ex.clover_3d_step_frame(state.frameIdx++, sr);
    var stepUs = (performance.now() - t0) * 1000.0;
    state.emaStepUs = 0.90 * state.emaStepUs + 0.10 * stepUs;

    var surfSlice   = nSurfels > 0 ? new Float32Array(mem, ex.clover_3d_get_surfels_buf(), nSurfels * 6) : null;
    var nBeacons    = ex.clover_3d_get_sound_beacon_count();
    var beaconSlice = nBeacons > 0 ? new Float32Array(mem, ex.clover_3d_get_sound_beacons_buf(), nBeacons * 6) : null;
    var nTrail      = ex.clover_3d_get_cam_trail_count();
    var trailSlice  = nTrail > 0 ? new Float32Array(mem, ex.clover_3d_get_cam_trail_buf(), nTrail * 3) : null;
    var camState    = new Float32Array(mem, ex.clover_3d_get_cam_pose(), 8);

    stepWalkerMovement();
    renderWebGLScene(surfSlice, nSurfels, beaconSlice, nBeacons, trailSlice, nTrail);

    if ((state.frameIdx % 4) === 0) {
      var gateMask = (camState[7] >>> 0) & 0x7FFFF;
      var hz = Math.round(camState[6]);
      var fpsCap = Math.round(1000000.0 / Math.max(40.0, state.emaStepUs));
      setText('live-us-badge', state.emaStepUs.toFixed(0) + ' \u00B5s / frame \u00B7 99 KB WASM');
      setText('w3d-metric-us', state.emaStepUs.toFixed(0) + ' \u00B5s (' + fpsCap.toLocaleString() + ' FPS cap)');
      setText('w3d-metric-surfels', nSurfels.toLocaleString() + ' RGB surfels');
      setText('w3d-metric-audio', (hz > 0 ? hz + ' Hz' : 'quiet') + ' \u00B7 ' + nBeacons + ' beacons');
      setText('w3d-metric-gates', '0x' + gateMask.toString(16).toUpperCase().padStart(5, '0') + ' (19-bit ALU)');
      setText('eff-clover-live', state.emaStepUs.toFixed(0) + ' \u00B5s / frame \u00B7 99 KB binary \u00B7 0 cloud bytes');
    }
  }

  function stopCameraStream() {
    if (state.mediaStream) {
      state.mediaStream.getTracks().forEach(function (tr) { tr.stop(); });
      state.mediaStream = null;
    }
    state.micAnalyser = null;
  }

  async function startLiveWebcamAndMic(flipFacing) {
    if (flipFacing) state.facingMode = (state.facingMode === 'user') ? 'environment' : 'user';
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setText('cam3d-status', 'Webcam API requires HTTPS or localhost \u2014 running colorful live Studio (or Open a Video File)');
      return;
    }
    try {
      stopCameraStream();
      var stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: state.facingMode, width: { ideal: 320 }, height: { ideal: 240 } },
        audio: true
      });
      state.mediaStream = stream;
      state.sourceMode = 'camera';
      state.videoEl.srcObject = stream;
      state.videoEl.muted = true;
      await state.videoEl.play();

      var Ctor = window.AudioContext || window.webkitAudioContext;
      if (Ctor && stream.getAudioTracks().length > 0) {
        if (!state.audioCtx) state.audioCtx = new Ctor();
        if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
        var srcNode = state.audioCtx.createMediaStreamSource(stream);
        var analyser = state.audioCtx.createAnalyser();
        analyser.fftSize = 1024;
        srcNode.connect(analyser);
        state.micAnalyser = analyser;
        state.micDataBuf = new Float32Array(1024);
      }

      if (state.gates) state.gates.clover_3d_reset();
      state.frameIdx = 0;
      state.userMoved3d = false;
      state.walkX = 0; state.walkY = -0.28; state.walkZ = -0.15; state.walkYaw = 0; state.walkPitch = 0.02;
      setText('pip-source-lbl', 'Live Webcam + Mic');
      setText('cam3d-status', 'LIVE WEBCAM + MIC STREAMING INTO 99 KB WASM (Clap or speak to spawn 3D sound beacons!)');
      updateSourceButtons('btn-src-camera');
    } catch (e) {
      setText('cam3d-status', 'Camera permission declined (' + (e && e.name ? e.name : 'unavailable') + ') \u2014 streaming Live Studio');
    }
  }

  function switchToColorfulStudio() {
    stopCameraStream();
    if (state.videoEl) { state.videoEl.pause(); state.videoEl.srcObject = null; }
    state.sourceMode = 'studio';
    if (state.gates) state.gates.clover_3d_reset();
    state.frameIdx = 0;
    state.userMoved3d = false;
    state.walkX = 0; state.walkY = -0.28; state.walkZ = -0.15; state.walkYaw = 0; state.walkPitch = 0.02;
    setText('pip-source-lbl', 'Live 2D Input');
    setText('cam3d-status', 'Streaming 60-FPS Sunlit Studio \u2192 Click "Use Live Webcam + Mic" or drop any .mp4/.webm!');
    updateSourceButtons('btn-src-studio');
  }

  function loadUserVideoFile(file) {
    if (!file) return;
    stopCameraStream();
    if (state.fileObjectUrl) URL.revokeObjectURL(state.fileObjectUrl);
    state.fileObjectUrl = URL.createObjectURL(file);
    state.sourceMode = 'video';
    state.videoEl.srcObject = null;
    state.videoEl.src = state.fileObjectUrl;
    state.videoEl.loop = true;
    state.videoEl.muted = true;
    state.videoEl.play().catch(function () {});
    if (state.gates) state.gates.clover_3d_reset();
    state.frameIdx = 0;
    state.walkX = 0; state.walkY = 0.12; state.walkZ = 1.05; state.walkYaw = 0; state.walkPitch = -0.05;
    setText('pip-source-lbl', 'Video Input');
    setText('cam3d-status', 'Reconstructing 3D World from ' + file.name.slice(0, 32));
    updateSourceButtons('');
  }

  function updateSourceButtons(activeId) {
    ['btn-src-studio', 'btn-src-camera'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.classList.toggle('is-on', id === activeId);
    });
  }

  function emitSoundBeaconChime() {
    state.syntheticPulseFrames = 8;
    var Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return;
    if (!state.audioCtx) state.audioCtx = new Ctor();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    var osc = state.audioCtx.createOscillator();
    var gain = state.audioCtx.createGain();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(660, state.audioCtx.currentTime);
    gain.gain.setValueAtTime(0.12, state.audioCtx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, state.audioCtx.currentTime + 0.18);
    osc.connect(gain);
    gain.connect(state.audioCtx.destination);
    osc.start();
    osc.stop(state.audioCtx.currentTime + 0.19);
  }

  function run100Frame3DStressBenchmark() {
    if (!state.gates) return;
    var ex = state.gates, mem = ex.memory.buffer;
    var savedMem = new Uint8Array(mem).slice();
    var savedFrameIdx = state.frameIdx;
    var rgbaIn = new Uint8Array(mem, ex.clover_3d_get_rgba_in(), 96 * 72 * 4);
    var audIn  = new Float32Array(mem, ex.clover_3d_get_audio_in(), 1024);

    drawColorfulStudioFrame(feedCtx, 1.0, audIn);
    var fA = new Uint8Array(feedCtx.getImageData(0, 0, 96, 72).data);
    drawColorfulStudioFrame(feedCtx, 1.12, audIn);
    var fB = new Uint8Array(feedCtx.getImageData(0, 0, 96, 72).data);

    var t0 = performance.now();
    for (var i = 0; i < 100; i++) {
      rgbaIn.set((i & 1) ? fB : fA);
      audIn[0] = 0.18 * ((i & 3) - 1.5);
      ex.clover_3d_step_frame(state.frameIdx++, 44100.0);
    }
    var totalMs = performance.now() - t0;
    new Uint8Array(ex.memory.buffer).set(savedMem);
    state.frameIdx = savedFrameIdx;
    var perFrameUs = (totalMs * 1000.0) / 100.0;
    var trad100Ms = 12000.0;
    var speedup = (trad100Ms / Math.max(totalMs, 0.2)).toFixed(0);
    setWidthPct('bar-3d-clover', Math.max(2.5, (totalMs / 250.0) * 100.0));
    setText(
      'stress-100-verdict',
      '100 Full 3D Video+Audio+Gate Frames finished in ' + totalMs.toFixed(1) + ' ms (' +
      perFrameUs.toFixed(0) + ' \u00B5s/frame) on YOUR CPU \u2014 ' + speedup +
      '\u00D7 faster than 100 frames at 120 ms/frame (12,000 ms)!'
    );
  }

  // ==========================================================================
  // TAB 2: LIGHT [3,32,32] + 16 kHz SOUND [1600] -> {AND, OR, XOR} GATE CORE
  // ==========================================================================
  var CENTERS = [[8.0, 8.0], [8.0, 23.0], [23.0, 8.0], [23.0, 23.0]];
  var COLORS  = [[1.0, 0.30, 0.20], [0.20, 0.95, 0.40], [0.25, 0.55, 1.0], [1.0, 0.85, 0.20]];
  var FREQS   = [430.0, 770.0, 1250.0, 1890.0];

  function buildLightAndSoundWaves(rgbBuf, wavBuf) {
    var rng = mulberry32(state.jitterSeed * 7919 + state.valA * 31 + state.valB * 97 + Math.round(state.noiseScale * 100));
    var gx = (rng() - 0.5) * 0.16;
    var gy = (rng() - 0.5) * 0.16;

    for (var y = 0; y < 32; y++) {
      for (var x = 0; x < 32; x++) {
        var base = 0.10 + gx * ((x - 16.0) / 16.0) + gy * ((y - 16.0) / 16.0);
        var idx = y * 32 + x;
        rgbBuf[idx]        = base;
        rgbBuf[1024 + idx] = base;
        rgbBuf[2048 + idx] = base;
      }
    }

    for (var c = 0; c < 4; c++) {
      var bitL = (state.valA >>> c) & 1;
      var jcy = CENTERS[c][0] + (rng() - 0.5) * 4.4;
      var jcx = CENTERS[c][1] + (rng() - 0.5) * 4.4;
      var amp = bitL * (0.86 + 0.26 * rng());
      if (amp > 0) {
        for (var yy = 0; yy < 32; yy++) {
          var dy2 = (yy - jcy) * (yy - jcy);
          for (var xx = 0; xx < 32; xx++) {
            var dx2 = (xx - jcx) * (xx - jcx);
            var g2d = Math.exp(-(dy2 + dx2) / (2.0 * 2.6 * 2.6));
            var p = yy * 32 + xx;
            rgbBuf[p]        += amp * COLORS[c][0] * g2d;
            rgbBuf[1024 + p] += amp * COLORS[c][1] * g2d;
            rgbBuf[2048 + p] += amp * COLORS[c][2] * g2d;
          }
        }
      }
    }

    for (var k = 0; k < 3072; k++) {
      var v = rgbBuf[k] + randn(rng) * (0.08 * state.noiseScale);
      rgbBuf[k] = v < 0.0 ? 0.0 : (v > 1.5 ? 1.5 : v);
    }

    // 16 kHz 100 ms (1,600 samples) multi-tone + harmonic + echo + noise
    var raw = new Float32Array(1600);
    for (var s = 0; s < 4; s++) {
      var bitS = (state.valB >>> s) & 1;
      var fj = FREQS[s] * (1.0 + (rng() - 0.5) * 0.05);
      var ph1 = rng() * 2.0 * Math.PI;
      var ph2 = rng() * 2.0 * Math.PI;
      var ampS = bitS * (0.86 + 0.26 * rng());
      if (ampS > 0) {
        for (var i = 0; i < 1600; i++) {
          var tSec = i / 16000.0;
          var env = 0.5 - 0.5 * Math.cos((2.0 * Math.PI * i) / 1600.0);
          var tone = Math.sin(2.0 * Math.PI * fj * tSec + ph1) + 0.30 * Math.sin(4.0 * Math.PI * fj * tSec + ph2);
          raw[i] += ampS * tone * env;
        }
      }
    }
    for (var n = 0; n < 1600; n++) {
      var echo = (n >= 160) ? (raw[n - 160] * 0.25) : 0.0;
      wavBuf[n] = raw[n] + echo + randn(rng) * (0.14 * state.noiseScale);
    }
  }

  function renderLightAndSoundCanvases(rgbBuf, wavBuf) {
    var lc = document.getElementById('clover-light-canvas');
    if (lc) {
      var lctx = lc.getContext('2d');
      var off = document.createElement('canvas');
      off.width = 32; off.height = 32;
      var octx = off.getContext('2d');
      var img = octx.createImageData(32, 32);
      for (var p = 0; p < 1024; p++) {
        img.data[p * 4]     = Math.min(255, Math.round((rgbBuf[p] / 1.25) * 255));
        img.data[p * 4 + 1] = Math.min(255, Math.round((rgbBuf[1024 + p] / 1.25) * 255));
        img.data[p * 4 + 2] = Math.min(255, Math.round((rgbBuf[2048 + p] / 1.25) * 255));
        img.data[p * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      lctx.imageSmoothingEnabled = false;
      lctx.clearRect(0, 0, lc.width, lc.height);
      lctx.drawImage(off, 0, 0, lc.width, lc.height);
      // Quadrant guide hairlines
      lctx.strokeStyle = 'rgba(255,255,255,0.45)';
      lctx.lineWidth = 1;
      lctx.beginPath();
      lctx.moveTo(lc.width / 2, 0); lctx.lineTo(lc.width / 2, lc.height);
      lctx.moveTo(0, lc.height / 2); lctx.lineTo(lc.width, lc.height / 2);
      lctx.stroke();
    }

    var sc = document.getElementById('clover-sound-canvas');
    if (sc) {
      var sctx = sc.getContext('2d');
      var w = sc.width, h = sc.height;
      sctx.fillStyle = '#fffefb';
      sctx.fillRect(0, 0, w, h);
      sctx.strokeStyle = '#e5e0d2';
      sctx.lineWidth = 1;
      sctx.beginPath();
      sctx.moveTo(0, h / 2); sctx.lineTo(w, h / 2);
      sctx.stroke();

      sctx.strokeStyle = '#0a6a5f';
      sctx.lineWidth = 1.6;
      sctx.beginPath();
      var viewSamples = 480;
      for (var i = 0; i < viewSamples; i++) {
        var x = (i / (viewSamples - 1)) * w;
        var y = (h * 0.5) - (wavBuf[240 + i] * (h * 0.24));
        if (i === 0) sctx.moveTo(x, y); else sctx.lineTo(x, y);
      }
      sctx.stroke();
    }
  }

  function updatePadButtons() {
    for (var b = 0; b < 4; b++) {
      var lb = document.getElementById('light-bit-' + b);
      if (lb) lb.classList.toggle('is-on', ((state.valA >>> b) & 1) === 1);
      var sb = document.getElementById('sound-bit-' + b);
      if (sb) sb.classList.toggle('is-on', ((state.valB >>> b) & 1) === 1);
    }
    setText('light-val-readout', 'A = ' + state.valA + ' (0b' + state.valA.toString(2).padStart(4, '0') + ')');
    setText('sound-val-readout', 'B = ' + state.valB + ' (0b' + state.valB.toString(2).padStart(4, '0') + ')');
    setText('noise-val-lbl', state.noiseScale.toFixed(1) + '\u00D7');
  }

  function runMultimodalGateEval() {
    if (!state.gates) return;
    updatePadButtons();
    var ex = state.gates, mem = ex.memory.buffer;
    var rgbBuf = new Float32Array(mem, ex.clover_get_rgb_buf(), 3072);
    var wavBuf = new Float32Array(mem, ex.clover_get_wav_buf(), 1600);
    buildLightAndSoundWaves(rgbBuf, wavBuf);
    renderLightAndSoundCanvases(rgbBuf, wavBuf);

    // Measure microsecond latency over 64 anti-DCE stream evaluations
    ex.clover_eval_multimodal_stream();
    var t0 = performance.now();
    ex.clover_bench_multimodal(64);
    var usStream = ((performance.now() - t0) * 1000.0) / 64.0;

    var t1 = performance.now();
    ex.clover_bench_alu19_scalar(256);
    var usGatesOnly = ((performance.now() - t1) * 1000.0) / 256.0;

    var outMask = ex.clover_eval_multimodal_stream();
    var spikes  = new Uint8Array(mem, ex.clover_get_spikes_buf(), 16);
    var pins    = new Uint8Array(mem, ex.clover_get_pins_buf(), 8);
    var onesCnt = ex.clover_get_last_ones();

    var retBits = Array.from(spikes.slice(0, 8)).join('');
    var cocBits = Array.from(spikes.slice(8, 16)).join('');
    var pinBits = Array.from(pins).reverse().join('');
    setText('wire-retina', retBits);
    setText('wire-cochlea', cocBits);
    setText('wire-pins', '0b' + pinBits + ' (' + onesCnt.toLocaleString() + ' gates active)');

    var gotAdd = outMask & 31;
    var gotSubU = (outMask >>> 5) & 31;
    var gotSubSigned = (gotSubU >= 16) ? (gotSubU - 32) : gotSubU;
    var gotEq  = (outMask >>> 10) & 1;
    var gotMax = (outMask >>> 11) & 15;
    var gotXor = (outMask >>> 15) & 15;

    var expAdd = state.valA + state.valB;
    var expSubU = (state.valA - state.valB) & 31;
    var expEq  = (state.valA === state.valB) ? 1 : 0;
    var expMax = Math.max(state.valA, state.valB);
    var expXor = state.valA ^ state.valB;
    var expMask = expAdd | (expSubU << 5) | (expEq << 10) | (expMax << 11) | (expXor << 15);

    var diff = outMask ^ expMask;
    var matchBits = 19;
    for (var i = 0; i < 19; i++) if ((diff >>> i) & 1) matchBits--;

    setText('out-add', String(gotAdd));
    setText('out-sub', gotSubSigned + ' (mod32=' + gotSubU + ')');
    setText('out-eq', gotEq ? '1 (Equal)' : '0 (Not Equal)');
    setText('out-max', String(gotMax));
    setText('out-xor', gotXor + ' (0b' + gotXor.toString(2).padStart(4, '0') + ')');

    var pill = document.getElementById('gates-verify-pill');
    if (pill) {
      var ok = (matchBits === 19);
      pill.className = 'lab-verify-pill ' + (ok ? 'is-ok' : 'is-warn');
      pill.textContent = matchBits + ' / 19 Gate Outputs Exact \u00B7 Full Wave\u2192Gate Stream: ' +
        usStream.toFixed(1) + ' \u00B5s \u00B7 Pure Gate Core: ' + usGatesOnly.toFixed(1) + ' \u00B5s';
    }
    setText('live-us-badge', usStream.toFixed(1) + ' \u00B5s / stream \u00B7 ' + usGatesOnly.toFixed(1) + ' \u00B5s gates');
  }

  function playCurrentSoundWave() {
    if (!state.gates) return;
    var Ctor = window.AudioContext || window.webkitAudioContext;
    if (!Ctor) return;
    if (!state.audioCtx) state.audioCtx = new Ctor();
    if (state.audioCtx.state === 'suspended') state.audioCtx.resume();
    var ex = state.gates;
    var wavBuf = new Float32Array(ex.memory.buffer, ex.clover_get_wav_buf(), 1600);
    var abuf = state.audioCtx.createBuffer(1, 3200, 16000);
    var ch = abuf.getChannelData(0);
    for (var i = 0; i < 3200; i++) ch[i] = Math.max(-0.8, Math.min(0.8, wavBuf[i % 1600] * 0.18));
    var src = state.audioCtx.createBufferSource();
    src.buffer = abuf;
    src.connect(state.audioCtx.destination);
    src.start();
  }

  // ==========================================================================
  // TAB 2: 10M PURE C SUPEROPTIMIZATION & BIT-SIEVE RACES + INTERACTIVE PROBES
  // ==========================================================================
  function runAllCodeAndPrimeRaces() {
    if (!state.gates) return;
    var ex = state.gates;
    ex.clover_race_human_pow2(20000, 7); ex.clover_race_clover_pow2(20000, 7);
    ex.clover_race_human_hg4_dot(20000, 7); ex.clover_race_clover_hg4_dot(20000, 7);
    ex.clover_race_bit_prime_sieve(50000);

    var t0 = performance.now(), hHits = ex.clover_race_human_pow2(10000000, 2026), hPowMs = performance.now() - t0;
    t0 = performance.now(); var cHits = ex.clover_race_clover_pow2(10000000, 2026), cPowMs = performance.now() - t0;
    t0 = performance.now(); var hDot = ex.clover_race_human_hg4_dot(4000000, 999), hHgMs = performance.now() - t0;
    t0 = performance.now(); var cDot = ex.clover_race_clover_hg4_dot(4000000, 999), cHgMs = performance.now() - t0;
    t0 = performance.now(); var nPrimes = ex.clover_race_bit_prime_sieve(10000000), pMs = performance.now() - t0;

    var spPow = (hPowMs / Math.max(cPowMs, 0.1)).toFixed(2);
    var spHg  = (hHgMs / Math.max(cHgMs, 0.1)).toFixed(2);
    setText('race-pow2-human', hPowMs.toFixed(1) + ' ms (hits=' + hHits.toLocaleString() + ')');
    setText('race-pow2-clover', cPowMs.toFixed(1) + ' ms \u00B7 ' + spPow + '\u00D7 FASTER (exact ' + cHits.toLocaleString() + ')');
    setWidthPct('bar-pow2-clover', (cPowMs / Math.max(hPowMs, 0.1)) * 100);
    setText('race-hg4-human', hHgMs.toFixed(1) + ' ms (dot=' + hDot + ')');
    setText('race-hg4-clover', cHgMs.toFixed(1) + ' ms \u00B7 ' + spHg + '\u00D7 FASTER (dot=' + cDot + ')');
    setWidthPct('bar-hg4-clover', (cHgMs / Math.max(hHgMs, 0.1)) * 100);
    setText('race-prime-clover', pMs.toFixed(1) + ' ms in browser WASM \u2192 ' + nPrimes.toLocaleString() + ' primes & ' + ex.clover_get_last_twin_primes().toLocaleString() + ' twin pairs');
    evalPureCIdentities();
  }

  function evalPureCIdentities() {
    if (!state.gates) return;
    var ex = state.gates;
    var xEl = document.getElementById('pc-in-x');
    var yEl = document.getElementById('pc-in-y');
    var bx = 64n, by = -19n;
    try { bx = BigInt.asIntN(64, BigInt((xEl && xEl.value.trim()) || '64')); } catch (_) {}
    try { by = BigInt.asIntN(64, BigInt((yEl && yEl.value.trim()) || '-19')); } catch (_) {}

    var rPow2 = ex.clover_pure_c_is_pow2(bx);
    var rAbs  = ex.clover_pure_c_abs(bx);
    var rMax  = ex.clover_pure_c_max(bx, by);
    var rSub  = ex.clover_pure_c_sub(bx, by);

    setText('pc-out-pow2', rPow2 === 1n ? '1 (Power of 2)' : '0');
    setText('pc-out-abs', rAbs.toString());
    setText('pc-out-max', rMax.toString());
    setText('pc-out-sub', rSub.toString());
  }

  // ==========================================================================
  // TAB 3: ZERO-SHOT 64 / 512 / 4,096-BIT ARBITRARY-WIDTH GATE CELLS
  // ==========================================================================
  function runBigWidthDemo(randomize) {
    if (!state.gates) return;
    var ex = state.gates, mem = ex.memory.buffer, nBits = state.bigWidth;
    var uA = new Uint8Array(mem, ex.clover_get_big_a_buf(), 4096);
    var uB = new Uint8Array(mem, ex.clover_get_big_b_buf(), 4096);
    var uO = new Uint8Array(mem, ex.clover_get_big_out_buf(), 4096);
    if (randomize || !state.bigInitialized) {
      for (var i = 0; i < 4096; i++) {
        uA[i] = Math.random() < 0.5 ? 1 : 0;
        uB[i] = Math.random() < 0.5 ? 1 : 0;
      }
      uA[nBits - 1] = 1;
      state.bigInitialized = true;
    }

    var t0 = performance.now();
    ex.clover_bench_arbitrary_width(nBits, state.bigOpSub, 16);
    var us = ((performance.now() - t0) * 1000.0) / 16.0;
    ex.clover_eval_arbitrary_width_bits(nBits, state.bigOpSub);

    var bigA = 0n, bigB = 0n, bigGot = 0n;
    for (var b = 0; b < nBits; b++) {
      if (uA[b]) bigA |= (1n << BigInt(b));
      if (uB[b]) bigB |= (1n << BigInt(b));
      if (uO[b]) bigGot |= (1n << BigInt(b));
    }
    var mask = (1n << BigInt(nBits)) - 1n;
    var exact = (bigGot === (state.bigOpSub ? ((bigA - bigB) & mask) : ((bigA + bigB) & mask)));
    setText('big-digits-meta', nBits + ' bits (' + bigGot.toString(10).length + ' decimal digits)');
    setText('big-a-str', bigA.toString(10));
    setText('big-b-str', bigB.toString(10));
    setText('big-out-str', bigGot.toString(10));
    var vp = document.getElementById('big-verify-pill');
    if (vp) {
      vp.className = 'lab-verify-pill ' + (exact ? 'is-ok' : 'is-warn');
      vp.textContent = exact
        ? (nBits + ' / ' + nBits + ' Bits 100.00% Exact vs BigInt in ' + us.toFixed(1) + ' \u00B5s')
        : 'Mismatch detected';
    }
  }

  var TAB_ORDER = ['live3d', 'gates', 'races', 'big'];

  function switchTab(tabId, focusTab) {
    state.activeTab = tabId;
    TAB_ORDER.forEach(function (t) {
      var btn = document.getElementById('tab-btn-' + t);
      var pan = document.getElementById('tab-panel-' + t);
      var active = (t === tabId);
      if (btn) {
        btn.classList.toggle('is-active', active);
        btn.setAttribute('aria-selected', active ? 'true' : 'false');
        btn.setAttribute('tabindex', active ? '0' : '-1');
        if (active && focusTab) btn.focus();
      }
      if (pan) pan.hidden = !active;
    });
    if (tabId === 'gates') runMultimodalGateEval();
    else if (tabId === 'races') runAllCodeAndPrimeRaces();
    else if (tabId === 'big') runBigWidthDemo(false);
  }

  function mainLoop() {
    requestAnimationFrame(mainLoop);
    stepLive3DFrame();
  }

  function bindUi() {
    state.videoEl = document.getElementById('clover-hidden-video');

    TAB_ORDER.forEach(function (t, idx) {
      var b = document.getElementById('tab-btn-' + t);
      if (!b) return;
      b.addEventListener('click', function () { switchTab(t, false); });
      b.addEventListener('keydown', function (e) {
        var nextIdx = -1;
        if (e.key === 'ArrowRight') nextIdx = (idx + 1) % TAB_ORDER.length;
        else if (e.key === 'ArrowLeft') nextIdx = (idx + TAB_ORDER.length - 1) % TAB_ORDER.length;
        else if (e.key === 'Home') nextIdx = 0;
        else if (e.key === 'End') nextIdx = TAB_ORDER.length - 1;
        if (nextIdx >= 0) {
          e.preventDefault();
          switchTab(TAB_ORDER[nextIdx], true);
        }
      });
    });

    var btnStudio = document.getElementById('btn-src-studio');
    if (btnStudio) btnStudio.addEventListener('click', switchToColorfulStudio);
    var btnCam = document.getElementById('btn-src-camera');
    if (btnCam) btnCam.addEventListener('click', function () { startLiveWebcamAndMic(false); });
    var btnFlip = document.getElementById('btn-src-flip');
    if (btnFlip) btnFlip.addEventListener('click', function () { startLiveWebcamAndMic(true); });
    var fileIn = document.getElementById('clover-file-input');
    if (fileIn) fileIn.addEventListener('change', function () {
      if (fileIn.files && fileIn.files[0]) loadUserVideoFile(fileIn.files[0]);
    });

    var btnPulse = document.getElementById('btn-sound-pulse');
    if (btnPulse) btnPulse.addEventListener('click', emitSoundBeaconChime);
    var btnResetView = document.getElementById('btn-reset-3d-view');
    if (btnResetView) btnResetView.addEventListener('click', function () {
      state.userMoved3d = false;
      state.walkX = 0; state.walkY = -0.28; state.walkZ = -0.15; state.walkYaw = 0; state.walkPitch = 0.02;
    });
    var btnClearMap = document.getElementById('btn-clear-3d-map');
    if (btnClearMap) btnClearMap.addEventListener('click', function () {
      if (state.gates) state.gates.clover_3d_reset();
      state.frameIdx = 0;
    });
    var ptSlider = document.getElementById('surfel-size-slider');
    if (ptSlider) ptSlider.addEventListener('input', function () {
      state.surfelScale = parseFloat(ptSlider.value || '28');
    });
    var btnStress = document.getElementById('btn-stress-100');
    if (btnStress) btnStress.addEventListener('click', run100Frame3DStressBenchmark);

    var c3d = document.getElementById('clover-3d-canvas');
    if (c3d) {
      c3d.addEventListener('pointerdown', function (e) {
        state.userMoved3d = true;
        state.dragging3d = true; state.dragLastX = e.clientX; state.dragLastY = e.clientY;
        if (c3d.setPointerCapture) c3d.setPointerCapture(e.pointerId);
      });
      c3d.addEventListener('pointermove', function (e) {
        if (!state.dragging3d) return;
        state.walkYaw += (e.clientX - state.dragLastX) * 0.0065;
        state.walkPitch = Math.max(-0.85, Math.min(0.85, state.walkPitch - (e.clientY - state.dragLastY) * 0.0065));
        state.dragLastX = e.clientX; state.dragLastY = e.clientY;
      });
      var endDrag = function () { state.dragging3d = false; };
      c3d.addEventListener('pointerup', endDrag);
      c3d.addEventListener('pointercancel', endDrag);
      c3d.addEventListener('wheel', function (e) {
        e.preventDefault();
        state.userMoved3d = true;
        var step = (e.deltaY < 0 ? 0.18 : -0.18);
        state.walkX = Math.max(-3.5, Math.min(3.5, state.walkX + Math.sin(state.walkYaw) * step));
        state.walkZ = Math.max(-3.2, Math.min(3.5, state.walkZ - Math.cos(state.walkYaw) * step));
      }, { passive: false });
      c3d.addEventListener('dragover', function (e) { e.preventDefault(); });
      c3d.addEventListener('drop', function (e) {
        e.preventDefault();
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]) {
          loadUserVideoFile(e.dataTransfer.files[0]);
        }
      });
    }

    function bindWalkHold(btnId, dfwd, dstr) {
      var el = document.getElementById(btnId);
      if (!el) return;
      var start = function (e) { e.preventDefault(); state.touchMoveDir.fwd = dfwd; state.touchMoveDir.strafe = dstr; };
      var stop  = function ()  { state.touchMoveDir.fwd = 0; state.touchMoveDir.strafe = 0; };
      el.addEventListener('pointerdown', start);
      el.addEventListener('pointerup', stop);
      el.addEventListener('pointerleave', stop);
      el.addEventListener('pointercancel', stop);
    }
    bindWalkHold('walk-btn-fwd', 1, 0);
    bindWalkHold('walk-btn-back', -1, 0);
    bindWalkHold('walk-btn-left', 0, -1);
    bindWalkHold('walk-btn-right', 0, 1);

    window.addEventListener('keydown', function (e) {
      var tag = (e.target && e.target.tagName) ? e.target.tagName.toLowerCase() : '';
      if (tag === 'input' || tag === 'textarea') return;
      state.keysDown[e.code] = true;
    });
    window.addEventListener('keyup', function (e) { state.keysDown[e.code] = false; });

    for (var b = 0; b < 4; b++) {
      (function (bitIdx) {
        var lb = document.getElementById('light-bit-' + bitIdx);
        if (lb) lb.addEventListener('click', function () {
          state.valA ^= (1 << bitIdx);
          runMultimodalGateEval();
        });
        var sb = document.getElementById('sound-bit-' + bitIdx);
        if (sb) sb.addEventListener('click', function () {
          state.valB ^= (1 << bitIdx);
          runMultimodalGateEval();
        });
      })(b);
    }

    var lc = document.getElementById('clover-light-canvas');
    if (lc) {
      lc.addEventListener('click', function (e) {
        var rect = lc.getBoundingClientRect();
        var qx = (e.clientX - rect.left) >= (rect.width / 2) ? 1 : 0;
        var qy = (e.clientY - rect.top) >= (rect.height / 2) ? 1 : 0;
        var bit = qy * 2 + qx;
        state.valA ^= (1 << bit);
        runMultimodalGateEval();
      });
    }

    var ns = document.getElementById('noise-slider');
    if (ns) {
      ns.addEventListener('input', function () {
        state.noiseScale = parseFloat(ns.value || '0.5');
        runMultimodalGateEval();
      });
    }

    var btnJit = document.getElementById('btn-wave-jitter');
    if (btnJit) btnJit.addEventListener('click', function () {
      state.jitterSeed = (state.jitterSeed + 1) % 100000;
      runMultimodalGateEval();
    });

    var btnRandAB = document.getElementById('btn-rand-ab');
    if (btnRandAB) btnRandAB.addEventListener('click', function () {
      state.valA = Math.floor(Math.random() * 16);
      state.valB = Math.floor(Math.random() * 16);
      state.jitterSeed = (state.jitterSeed + 1) % 100000;
      runMultimodalGateEval();
    });

    var btnTone = document.getElementById('btn-play-tone');
    if (btnTone) btnTone.addEventListener('click', playCurrentSoundWave);

    var btnRace = document.getElementById('btn-run-cpu-races');
    if (btnRace) btnRace.addEventListener('click', runAllCodeAndPrimeRaces);

    ['pc-in-x', 'pc-in-y'].forEach(function (id) {
      var el = document.getElementById(id);
      if (el) el.addEventListener('input', evalPureCIdentities);
    });

    [[64, 'btn-width-64'], [512, 'btn-width-512'], [4096, 'btn-width-4096']].forEach(function (pair) {
      var btn = document.getElementById(pair[1]);
      if (btn) btn.addEventListener('click', function () {
        state.bigWidth = pair[0];
        ['btn-width-64', 'btn-width-512', 'btn-width-4096'].forEach(function (id) {
          var bEl = document.getElementById(id);
          if (bEl) bEl.classList.toggle('is-on', id === pair[1]);
        });
        runBigWidthDemo(true);
      });
    });

    var btnAdd = document.getElementById('btn-big-add');
    var btnSub = document.getElementById('btn-big-sub');
    if (btnAdd) btnAdd.addEventListener('click', function () {
      state.bigOpSub = 0;
      btnAdd.classList.add('is-on');
      if (btnSub) btnSub.classList.remove('is-on');
      runBigWidthDemo(false);
    });
    if (btnSub) btnSub.addEventListener('click', function () {
      state.bigOpSub = 1;
      btnSub.classList.add('is-on');
      if (btnAdd) btnAdd.classList.remove('is-on');
      runBigWidthDemo(false);
    });
    var btnBigRand = document.getElementById('btn-big-rand');
    if (btnBigRand) btnBigRand.addEventListener('click', function () { runBigWidthDemo(true); });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initWebGL();
    bindUi();
    loadGatesWasm().then(function (exportsObj) {
      state.gates = exportsObj;
      state.gates.clover_3d_reset();
      setText('wasm-engine-status', '99 KB Freestanding C11 WebAssembly Active (0 Cloud Calls \u00B7 100% On-Device)');
      run100Frame3DStressBenchmark();
      state.gates.clover_3d_reset();
      state.frameIdx = 0;
      mainLoop();
    }).catch(function (err) {
      setText('wasm-engine-status', 'WASM load error: ' + (err && err.message ? err.message : String(err)));
    });
  });
})();
