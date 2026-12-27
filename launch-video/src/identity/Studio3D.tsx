import React, {useLayoutEffect, useMemo} from 'react';
import {useThree} from '@react-three/fiber';
import {Environment, Lightformer, RoundedBox} from '@react-three/drei';
import * as THREE from 'three';
import {FERRUM_PALETTE} from './tokens';

/**
 * Deterministic procedural PBR canvas textures for studio industrial materials.
 * Zero network fetches, 100% deterministic across headless Chromium frames.
 */
function createBrushedAluminiumTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 512;
  canvas.height = 512;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#808080';
  ctx.fillRect(0, 0, 512, 512);

  // Deterministic LCG PRNG for fine anisotropic brushed lines
  let seed = 133791;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let y = 0; y < 512; y++) {
    const shade = Math.floor(105 + rand() * 52);
    ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
    ctx.fillRect(0, y, 512, 1);
  }
  for (let i = 0; i < 650; i++) {
    const y = Math.floor(rand() * 512);
    const x = Math.floor(rand() * 512);
    const w = 40 + rand() * 240;
    const v = Math.floor(85 + rand() * 95);
    ctx.fillStyle = `rgba(${v},${v},${v},0.32)`;
    ctx.fillRect(x, y, w, 1);
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(2, 2);
  tex.needsUpdate = true;
  return tex;
}

function createCeramicMicroGrainTexture(): THREE.CanvasTexture {
  const canvas = document.createElement('canvas');
  canvas.width = 256;
  canvas.height = 256;
  const ctx = canvas.getContext('2d')!;
  const img = ctx.createImageData(256, 256);

  let seed = 424242;
  const rand = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;
    return seed / 4294967296;
  };

  for (let i = 0; i < img.data.length; i += 4) {
    const v = Math.floor(116 + rand() * 24);
    img.data[i] = v;
    img.data[i + 1] = v;
    img.data[i + 2] = v;
    img.data[i + 3] = 255;
  }
  ctx.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(3, 3);
  tex.needsUpdate = true;
  return tex;
}

export function useStudioMaterials() {
  return useMemo(() => {
    const brushedTex = createBrushedAluminiumTexture();
    const ceramicTex = createCeramicMicroGrainTexture();

    /** Warm Bone matte ceramic (Braun / Teenage Engineering sculptural feel) */
    const matteCeramicBone = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#DDD8CC'),
      roughness: 0.54,
      metalness: 0.02,
      clearcoat: 0.14,
      clearcoatRoughness: 0.44,
      bumpMap: ceramicTex,
      bumpScale: 0.005,
      envMapIntensity: 0.82,
    });

    /** Soft-touch industrial carbon plastic */
    const softTouchCarbon = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#232522'),
      roughness: 0.56,
      metalness: 0.08,
      clearcoat: 0.14,
      clearcoatRoughness: 0.48,
      bumpMap: ceramicTex,
      bumpScale: 0.005,
      envMapIntensity: 1.05,
    });

    /** Brushed machined aluminium (derived from Titanium Grey) */
    const brushedAluminium = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#C4C8C0'),
      roughness: 0.28,
      metalness: 0.88,
      bumpMap: brushedTex,
      bumpScale: 0.014,
      roughnessMap: brushedTex,
      clearcoat: 0.12,
      clearcoatRoughness: 0.28,
      envMapIntensity: 1.35,
    });

    /** Bead-blasted darker titanium frame */
    const darkTitanium = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#565A53'),
      roughness: 0.38,
      metalness: 0.78,
      bumpMap: ceramicTex,
      bumpScale: 0.006,
      envMapIntensity: 1.2,
    });

    /** Anodized Oxide Orange coated metal — signature FERRUM hardware finish */
    const oxideMetal = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(FERRUM_PALETTE.oxide),
      roughness: 0.32,
      metalness: 0.58,
      clearcoat: 0.34,
      clearcoatRoughness: 0.24,
      bumpMap: ceramicTex,
      bumpScale: 0.004,
      envMapIntensity: 1.25,
    });

    /** Acid Lime tactile indicator polymer (satin ceramic-resin glow) */
    const acidLimeAccent = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color(FERRUM_PALETTE.acidLime),
      emissive: new THREE.Color(FERRUM_PALETTE.acidLime),
      emissiveIntensity: 0.22,
      roughness: 0.26,
      metalness: 0.05,
      clearcoat: 0.6,
      clearcoatRoughness: 0.15,
      envMapIntensity: 1.1,
    });

    /** Translucent smoked resin housing — alpha-safe glossy polycarbonate/acrylic */
    const smokedResin = new THREE.MeshPhysicalMaterial({
      color: new THREE.Color('#313430'),
      transparent: true,
      opacity: 0.42,
      roughness: 0.1,
      metalness: 0.08,
      clearcoat: 1.0,
      clearcoatRoughness: 0.05,
      ior: 1.5,
      reflectivity: 0.9,
      depthWrite: false,
      envMapIntensity: 1.85,
    });

    return {
      matteCeramicBone,
      softTouchCarbon,
      brushedAluminium,
      darkTitanium,
      oxideMetal,
      acidLimeAccent,
      smokedResin,
    };
  }, []);
}

export const StudioCamera: React.FC<{
  position: [number, number, number];
  target: [number, number, number];
  fov?: number;
}> = ({position, target, fov = 30}) => {
  const {camera} = useThree();
  useLayoutEffect(() => {
    camera.position.set(position[0], position[1], position[2]);
    camera.lookAt(target[0], target[1], target[2]);
    if (camera instanceof THREE.PerspectiveCamera) {
      camera.fov = fov;
      camera.updateProjectionMatrix();
    }
  }, [camera, position[0], position[1], position[2], target[0], target[1], target[2], fov]);
  return null;
};

/**
 * Bright industrial product photography studio lighting (softboxes + realistic contact shadows).
 * Mode 'light' suits Bone/Titanium/Oxide posters; 'dark' suits Carbon Black hero monoliths.
 */
export const StudioLightRig: React.FC<{
  mode?: 'light' | 'dark' | 'oxide';
  shadowY?: number;
  shadowOpacity?: number;
  showFloorShadow?: boolean;
}> = ({mode = 'light', shadowY = -1.65, shadowOpacity = 0.24, showFloorShadow = true}) => {
  const isDark = mode === 'dark';
  return (
    <>
      <ambientLight intensity={isDark ? 0.42 : 0.72} color={isDark ? '#D4D6CE' : '#F6F3EC'} />
      {/* Main overhead-left softbox key light casting crisp-soft studio shadow */}
      <directionalLight
        position={[4.8, 8.2, 6.2]}
        intensity={isDark ? 2.6 : 2.2}
        color="#FFFDF8"
        castShadow
        shadow-mapSize-width={2048}
        shadow-mapSize-height={2048}
        shadow-camera-near={1}
        shadow-camera-far={25}
        shadow-camera-left={-5.5}
        shadow-camera-right={5.5}
        shadow-camera-top={5.5}
        shadow-camera-bottom={-5.5}
        shadow-bias={-0.0004}
        shadow-radius={4}
      />
      {/* Cool titanium studio fill card */}
      <directionalLight
        position={[-6.5, 3.5, 4.5]}
        intensity={isDark ? 1.15 : 1.05}
        color="#DDE2D8"
      />
      {/* Back-right warm rim light to sculpt chamfered edges */}
      <directionalLight
        position={[3.5, 4.2, -6.5]}
        intensity={isDark ? 1.9 : 1.45}
        color={mode === 'oxide' ? '#FFE4D6' : '#FFF8EE'}
      />

      {/* Transparent shadow-catcher ground plane for authentic physical contact shadows */}
      {showFloorShadow && (
        <mesh
          rotation={[-Math.PI / 2, 0, 0]}
          position={[0, shadowY, 0]}
          receiveShadow
        >
          <planeGeometry args={[28, 28]} />
          <shadowMaterial transparent opacity={shadowOpacity} color="#171816" />
        </mesh>
      )}

      <Environment resolution={512} frames={1}>
        {/* Giant overhead daylight softbox */}
        <Lightformer
          form="rect"
          intensity={isDark ? 3.8 : 4.4}
          color="#FFFDF8"
          scale={[16, 10, 1]}
          position={[0, 8, 2]}
          rotation={[Math.PI / 2.2, 0, 0]}
        />
        {/* Front-left studio bounce flag */}
        <Lightformer
          form="rect"
          intensity={isDark ? 2.2 : 2.9}
          color="#EDEAE2"
          scale={[10, 8, 1]}
          position={[-8, 2.5, 6]}
          rotation={[0, Math.PI / 3, 0]}
        />
        {/* Right specular rim strip */}
        <Lightformer
          form="rect"
          intensity={isDark ? 3.2 : 2.6}
          color="#FFFFFF"
          scale={[3.2, 12, 1]}
          position={[8.5, 3.2, 3.5]}
          rotation={[0, -Math.PI / 2.6, 0]}
        />
        {/* Subtle warm oxide bounce accent from bottom-right */}
        <Lightformer
          form="rect"
          intensity={mode === 'oxide' ? 2.6 : 1.0}
          color={FERRUM_PALETTE.oxide}
          scale={[10, 4, 1]}
          position={[5, -3.5, 5]}
          rotation={[-Math.PI / 4, -Math.PI / 5, 0]}
        />
        {/* Clean cyclorama floor bounce so undersides stay rich, never muddy black */}
        <Lightformer
          form="ring"
          intensity={isDark ? 0.9 : 1.9}
          color="#DCD8CE"
          scale={18}
          position={[0, -6, 0]}
          rotation={[-Math.PI / 2, 0, 0]}
        />
      </Environment>
    </>
  );
};

/**
 * SCULPTURE 01: Rounded Industrial GPU Compute Module (SF-01)
 * Matte Bone ceramic chassis + brushed aluminium heatsink fins + anodized oxide compute core
 * + translucent smoked-resin top shield + Acid Lime precision register pin.
 */
export const TactileGpuModule3D: React.FC<{
  rotation?: [number, number, number];
  scale?: number;
  coverLift?: number;
  coreLift?: number;
}> = ({rotation = [0.44, -0.52, 0.14], scale = 1, coverLift = 0, coreLift = 0}) => {
  const m = useStudioMaterials();
  return (
    <group rotation={rotation} scale={scale}>
      {/* Main rounded ceramic lower body */}
      <RoundedBox
        args={[3.5, 0.62, 2.55]}
        radius={0.24}
        smoothness={6}
        castShadow
        receiveShadow
        material={m.matteCeramicBone}
        position={[0, -0.22, 0]}
      />

      {/* Recessed soft-touch carbon middle deck */}
      <RoundedBox
        args={[3.16, 0.24, 2.22]}
        radius={0.14}
        smoothness={5}
        castShadow
        receiveShadow
        material={m.softTouchCarbon}
        position={[0, 0.14, 0]}
      />

      {/* Precision brushed-aluminium heatsink fin array (left bank) */}
      {Array.from({length: 7}).map((_, i) => (
        <RoundedBox
          key={`fin-${i}`}
          args={[0.92, 0.34, 0.12]}
          radius={0.03}
          smoothness={3}
          castShadow
          receiveShadow
          material={m.brushedAluminium}
          position={[-0.96, 0.31, -0.78 + i * 0.26]}
        />
      ))}

      {/* Central anodized Oxide Orange SM compute die + brushed bevel collar */}
      <group position={[0, coreLift, 0]}>
        <RoundedBox
          args={[1.28, 0.26, 1.28]}
          radius={0.1}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.brushedAluminium}
          position={[0.42, 0.28, -0.05]}
        />
        <RoundedBox
          args={[0.98, 0.34, 0.98]}
          radius={0.09}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.oxideMetal}
          position={[0.42, 0.36, -0.05]}
        />

        {/* 3x3 precision silicon micro-tile grid etched onto the oxide core */}
        {[-0.28, 0, 0.28].map((dx, xi) =>
          [-0.28, 0, 0.28].map((dz, zi) => (
            <RoundedBox
              key={`tile-${xi}-${zi}`}
              args={[0.2, 0.08, 0.2]}
              radius={0.02}
              smoothness={2}
              material={xi === 1 && zi === 1 ? m.acidLimeAccent : m.softTouchCarbon}
              position={[0.42 + dx, 0.54, -0.05 + dz]}
            />
          ))
        )}
      </group>

      {/* Precision dark-titanium standoff posts supporting the smoked-resin shield */}
      {[
        [-1.42, 0.36, -0.96],
        [1.42, 0.36, -0.96],
        [-1.42, 0.36, 0.96],
        [1.42, 0.36, 0.96],
      ].map(([x, y, z], i) => (
        <mesh
          key={`bolt-${i}`}
          position={[x, y, z]}
          castShadow
          material={m.brushedAluminium}
        >
          <cylinderGeometry args={[0.085, 0.085, 0.38, 24]} />
        </mesh>
      ))}

      {/* Precision Acid Lime side indicator bar */}
      <RoundedBox
        args={[0.56, 0.1, 0.08]}
        radius={0.03}
        smoothness={3}
        material={m.acidLimeAccent}
        position={[1.05, -0.18, 1.27]}
      />

      {/* Translucent smoked-resin protective top optical cover seated cleanly onto standoffs */}
      <RoundedBox
        args={[3.18, 0.12, 2.24]}
        radius={0.12}
        smoothness={5}
        material={m.smokedResin}
        position={[0, 0.57 + coverLift, 0]}
      />
    </group>
  );
};

/**
 * SCULPTURE 02: Tactile FERRUM Hardware Monogram Die (SF-03 Pause & SF-04 Brand Slam)
 * Rounded ceramic/carbon hardware keycap block with recessed brushed-aluminium & oxide F bars
 * and glowing Acid Lime corner register jewel.
 */
export const FerrumDieMonogram3D: React.FC<{
  variant?: 'carbon-chassis' | 'bone-chassis';
  rotation?: [number, number, number];
  scale?: number;
  oxidePopZ?: number;
}> = ({variant = 'carbon-chassis', rotation = [0.22, -0.28, 0.05], scale = 1, oxidePopZ = 0}) => {
  const m = useStudioMaterials();
  const isBone = variant === 'bone-chassis';
  const bodyMat = isBone ? m.matteCeramicBone : m.softTouchCarbon;
  const barMat = isBone ? m.softTouchCarbon : m.matteCeramicBone;

  return (
    <group rotation={rotation} scale={scale}>
      {/* Brushed aluminium lower chamfered bezel base */}
      <RoundedBox
        args={[2.22, 2.22, 0.42]}
        radius={0.42}
        smoothness={7}
        castShadow
        receiveShadow
        material={m.brushedAluminium}
        position={[0, 0, -0.2]}
      />
      {/* Main rounded soft-touch or ceramic upper block */}
      <RoundedBox
        args={[2.12, 2.12, 0.56]}
        radius={0.38}
        smoothness={7}
        castShadow
        receiveShadow
        material={bodyMat}
        position={[0, 0, 0.12]}
      />
      {/* Precision machined F — vertical spine */}
      <RoundedBox
        args={[0.34, 1.24, 0.18]}
        radius={0.06}
        smoothness={4}
        castShadow
        material={barMat}
        position={[-0.4, 0.0, 0.44]}
      />
      {/* Precision machined F — top bar cleanly interlocked flush with spine */}
      <RoundedBox
        args={[1.14, 0.3, 0.18]}
        radius={0.06}
        smoothness={4}
        castShadow
        material={barMat}
        position={[0.0, 0.47, 0.44]}
      />
      {/* Precision machined F — middle Oxide Orange inlaid modular bar (clean precision gap from spine) */}
      <RoundedBox
        args={[0.56, 0.28, 0.2]}
        radius={0.06}
        smoothness={4}
        castShadow
        material={m.oxideMetal}
        position={[0.13, 0.01, 0.45 + oxidePopZ]}
      />
      {/* Acid Lime status jewel stud */}
      <mesh position={[0.45, -0.45, 0.46]} rotation={[Math.PI / 2, 0, 0]} castShadow material={m.acidLimeAccent}>
        <cylinderGeometry args={[0.14, 0.14, 0.16, 32]} />
      </mesh>
    </group>
  );
};

/**
 * SCULPTURE 03: Exploded 5-Layer Tactile Architecture Stack (SF-05)
 * Each layer uses a distinct physical material from the FERRUM material palette:
 * L1 Matte Ceramic (API/CLI) -> L2 Brushed Aluminium (Scheduler) -> L3 Smoked Resin + KV cubes (Paged KV)
 * -> L4 Anodized Oxide Metal (CUDA Kernels) -> L5 Soft-Touch Carbon Plinth (RTX 5070 sm_120).
 */
export const ModularStack3D: React.FC<{
  spread?: number;
  rotation?: [number, number, number];
}> = ({spread = 0.72, rotation = [0.42, -0.64, 0.06]}) => {
  const m = useStudioMaterials();
  const yPositions = [2, 1, 0, -1, -2].map((i) => i * spread);

  return (
    <group rotation={rotation} position={[0, 0.08, 0]}>
      {/* Vertical precision alignment guide rods (brushed aluminium) */}
      {[
        [-1.18, -0.82],
        [1.18, -0.82],
        [-1.18, 0.82],
        [1.18, 0.82],
      ].map(([x, z], i) => (
        <mesh key={`rod-${i}`} position={[x, 0, z]} material={m.brushedAluminium}>
          <cylinderGeometry args={[0.032, 0.032, spread * 4.5, 16]} />
        </mesh>
      ))}

      {/* Layer 1 (Top): Matte Ceramic Bone — CLI / Axum API */}
      <group position={[0, yPositions[0], 0]}>
        <RoundedBox
          args={[2.75, 0.28, 1.95]}
          radius={0.11}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.matteCeramicBone}
        />
        <RoundedBox
          args={[0.72, 0.1, 0.22]}
          radius={0.04}
          smoothness={3}
          material={m.acidLimeAccent}
          position={[-0.74, 0.16, 0.54]}
        />
        <RoundedBox
          args={[0.92, 0.08, 0.16]}
          radius={0.03}
          smoothness={3}
          material={m.softTouchCarbon}
          position={[0.42, 0.15, -0.42]}
        />
      </group>

      {/* Layer 2: Brushed Aluminium — Continuous Scheduler */}
      <group position={[0.14, yPositions[1], 0]}>
        <RoundedBox
          args={[2.75, 0.26, 1.95]}
          radius={0.1}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.brushedAluminium}
        />
        {/* 4 modular batch slots */}
        {[-0.84, -0.28, 0.28, 0.84].map((x, idx) => (
          <RoundedBox
            key={`slot-${idx}`}
            args={[0.4, 0.1, 1.1]}
            radius={0.03}
            smoothness={3}
            material={idx === 1 ? m.oxideMetal : m.softTouchCarbon}
            position={[x, 0.14, 0]}
          />
        ))}
      </group>

      {/* Layer 3: Translucent Smoked Resin housing + 12 modular Ceramic/Oxide KV blocks */}
      <group position={[-0.12, yPositions[2], 0]}>
        <RoundedBox
          args={[2.78, 0.34, 1.98]}
          radius={0.12}
          smoothness={5}
          material={m.smokedResin}
        />
        {[-0.84, -0.28, 0.28, 0.84].map((x, xi) =>
          [-0.5, 0, 0.5].map((z, zi) => (
            <RoundedBox
              key={`kv-${xi}-${zi}`}
              args={[0.42, 0.2, 0.38]}
              radius={0.05}
              smoothness={3}
              castShadow
              material={
                xi === 0
                  ? m.acidLimeAccent
                  : (xi + zi) % 2 === 0
                    ? m.matteCeramicBone
                    : m.oxideMetal
              }
              position={[x, 0, z]}
            />
          ))
        )}
      </group>

      {/* Layer 4: Anodized Oxide Orange Metal — Custom CUDA Kernels & Graphs */}
      <group position={[0.1, yPositions[3], 0]}>
        <RoundedBox
          args={[2.75, 0.3, 1.95]}
          radius={0.11}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.oxideMetal}
        />
        <RoundedBox
          args={[1.8, 0.1, 0.14]}
          radius={0.03}
          smoothness={3}
          material={m.brushedAluminium}
          position={[0, 0.16, -0.42]}
        />
        <RoundedBox
          args={[1.8, 0.1, 0.14]}
          radius={0.03}
          smoothness={3}
          material={m.brushedAluminium}
          position={[0, 0.16, 0.42]}
        />
      </group>

      {/* Layer 5 (Base): Soft-Touch Carbon Plinth — RTX 5070 sm_120 Silicon */}
      <group position={[0, yPositions[4], 0]}>
        <RoundedBox
          args={[2.95, 0.4, 2.15]}
          radius={0.14}
          smoothness={5}
          castShadow
          receiveShadow
          material={m.softTouchCarbon}
        />
        <RoundedBox
          args={[2.45, 0.08, 1.65]}
          radius={0.06}
          smoothness={3}
          material={m.darkTitanium}
          position={[0, 0.21, 0]}
        />
      </group>
    </group>
  );
};

/**
 * SCULPTURE 04: Modular Paged KV-Cache Tensor Cartridges on Brushed Aluminium Carrier (SF-08)
 * Tactile ceramic, smoked-resin, oxide-orange, and acid-lime interlocking tensor blocks.
 */
export const PagedKvCartridgeRack3D: React.FC<{
  rotation?: [number, number, number];
  phase?: number;
}> = ({rotation = [0.46, 0.56, -0.08], phase = 0}) => {
  const m = useStudioMaterials();
  const blocks: Array<{
    x: number;
    z: number;
    yLift: number;
    waveOffset: number;
    kind: 'shared' | 'active' | 'ceramic' | 'resin';
  }> = [
    {x: -1.05, z: -0.7, yLift: 0.0, waveOffset: 0.0, kind: 'shared'},
    {x: -0.35, z: -0.7, yLift: 0.0, waveOffset: 0.4, kind: 'shared'},
    {x: 0.35, z: -0.7, yLift: 0.0, waveOffset: 0.8, kind: 'ceramic'},
    {x: 1.05, z: -0.7, yLift: 0.28, waveOffset: 1.1, kind: 'active'},

    {x: -1.05, z: 0.0, yLift: 0.0, waveOffset: 0.6, kind: 'shared'},
    {x: -0.35, z: 0.0, yLift: 0.0, waveOffset: 1.0, kind: 'ceramic'},
    {x: 0.35, z: 0.0, yLift: 0.46, waveOffset: 1.7, kind: 'active'},
    {x: 1.05, z: 0.0, yLift: 0.0, waveOffset: 1.3, kind: 'resin'},

    {x: -1.05, z: 0.7, yLift: 0.0, waveOffset: 0.9, kind: 'ceramic'},
    {x: -0.35, z: 0.7, yLift: 0.2, waveOffset: 2.1, kind: 'resin'},
    {x: 0.35, z: 0.7, yLift: 0.0, waveOffset: 1.5, kind: 'ceramic'},
    {x: 1.05, z: 0.7, yLift: 0.62, waveOffset: 2.5, kind: 'active'},
  ];

  return (
    <group rotation={rotation} position={[0, -0.15, 0]}>
      {/* Precision-machined brushed aluminium carrier tray */}
      <RoundedBox
        args={[3.3, 0.28, 2.55]}
        radius={0.14}
        smoothness={6}
        castShadow
        receiveShadow
        material={m.brushedAluminium}
        position={[0, -0.36, 0]}
      />
      {/* Dark titanium inner socket bed */}
      <RoundedBox
        args={[2.96, 0.14, 2.2]}
        radius={0.08}
        smoothness={4}
        receiveShadow
        material={m.softTouchCarbon}
        position={[0, -0.18, 0]}
      />

      {/* 12 modular physical KV tensor cartridges */}
      {blocks.map((b, idx) => {
        const mat =
          b.kind === 'active'
            ? m.oxideMetal
            : b.kind === 'resin'
              ? m.smokedResin
              : b.kind === 'shared'
                ? m.matteCeramicBone
                : m.darkTitanium;
        const dynamicBob =
          phase === 0
            ? 0
            : b.kind === 'active'
              ? Math.sin(phase * 2.2 + b.waveOffset) * 0.22
              : b.kind === 'resin'
                ? Math.sin(phase * 1.8 + b.waveOffset) * 0.12
                : Math.max(0, Math.sin(phase * 1.4 + b.waveOffset)) * 0.05;
        return (
          <group key={idx} position={[b.x, 0.22 + Math.max(0, b.yLift + dynamicBob), b.z]}>
            <RoundedBox
              args={[0.58, 0.62, 0.58]}
              radius={0.09}
              smoothness={5}
              castShadow
              receiveShadow
              material={mat}
            />
            {/* Top tactile cap / status pin */}
            {b.kind === 'shared' && (
              <RoundedBox
                args={[0.26, 0.08, 0.12]}
                radius={0.03}
                smoothness={2}
                material={m.acidLimeAccent}
                position={[0, 0.33, 0.14]}
              />
            )}
            {b.kind === 'active' && (
              <RoundedBox
                args={[0.34, 0.07, 0.34]}
                radius={0.03}
                smoothness={2}
                material={m.matteCeramicBone}
                position={[0, 0.33, 0]}
              />
            )}
            {b.kind === 'resin' && (
              <RoundedBox
                args={[0.28, 0.32, 0.28]}
                radius={0.04}
                smoothness={3}
                material={m.brushedAluminium}
                position={[0, 0, 0]}
              />
            )}
          </group>
        );
      })}
    </group>
  );
};
