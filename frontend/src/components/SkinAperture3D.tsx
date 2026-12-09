import React, { useEffect, useRef, useState } from 'react';
import * as THREE from 'three';
import { Eye, Layers, Play, Pause, Sparkles } from 'lucide-react';

type VisualizationMode = 'aperture' | 'dermal' | 'saliency';

export const SkinAperture3D: React.FC = () => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [mode, setMode] = useState<VisualizationMode>('aperture');
  const [isPlaying, setIsPlaying] = useState<boolean>(true);
  const isPlayingRef = useRef<boolean>(true);
  const mouseTargetRef = useRef<{ x: number; y: number }>({ x: 0, y: 0 });
  const latticeMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const coreMatRef = useRef<THREE.MeshStandardMaterial | null>(null);
  const ringMat1Ref = useRef<THREE.MeshBasicMaterial | null>(null);
  const ringMat2Ref = useRef<THREE.MeshBasicMaterial | null>(null);

  useEffect(() => {
    isPlayingRef.current = isPlaying;
  }, [isPlaying]);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    if (prefersReducedMotion) {
      setIsPlaying(false);
      isPlayingRef.current = false;
    }

    const scene = new THREE.Scene();
    const width = mount.clientWidth || 420;
    const height = 340;

    const camera = new THREE.PerspectiveCamera(42, width / height, 0.1, 1000);
    camera.position.z = 82;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: 'high-performance',
      });
    } catch {
      return;
    }
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    mount.appendChild(renderer.domElement);

    const mainGroup = new THREE.Group();
    scene.add(mainGroup);

    // 1. Polarized Dermoscopy Optical Rings
    const ringGeo1 = new THREE.RingGeometry(23.5, 24.1, 72);
    const ringMat1 = new THREE.MeshBasicMaterial({
      color: 0x145c46,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.78,
    });
    ringMat1Ref.current = ringMat1;
    const ring1 = new THREE.Mesh(ringGeo1, ringMat1);
    mainGroup.add(ring1);

    const ringGeo2 = new THREE.RingGeometry(28.5, 29.0, 72);
    const ringMat2 = new THREE.MeshBasicMaterial({
      color: 0xa8bfa8,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.56,
    });
    ringMat2Ref.current = ringMat2;
    const ring2 = new THREE.Mesh(ringGeo2, ringMat2);
    mainGroup.add(ring2);

    const ringGeo3 = new THREE.RingGeometry(18.5, 18.8, 64);
    const ringMat3 = new THREE.MeshBasicMaterial({
      color: 0x194b3b,
      side: THREE.DoubleSide,
      transparent: true,
      opacity: 0.65,
    });
    const ring3 = new THREE.Mesh(ringGeo3, ringMat3);
    mainGroup.add(ring3);

    // Optical Measurement Crosshairs
    const lineMat = new THREE.LineBasicMaterial({
      color: 0xa8bfa8,
      transparent: true,
      opacity: 0.48,
    });
    const crosshairGeoH = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-31, 0, 0),
      new THREE.Vector3(31, 0, 0),
    ]);
    mainGroup.add(new THREE.Line(crosshairGeoH, lineMat));

    const crosshairGeoV = new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -31, 0),
      new THREE.Vector3(0, 31, 0),
    ]);
    mainGroup.add(new THREE.Line(crosshairGeoV, lineMat));

    // 2. Outer Epidermal Cellular Lattice
    const latticeGeo = new THREE.IcosahedronGeometry(13.5, 2);
    const latticeMat = new THREE.MeshStandardMaterial({
      color: 0x145c46,
      wireframe: true,
      transparent: true,
      opacity: 0.68,
      roughness: 0.35,
      metalness: 0.25,
    });
    latticeMatRef.current = latticeMat;
    const lattice = new THREE.Mesh(latticeGeo, latticeMat);
    mainGroup.add(lattice);

    // 3. Inner Molecular / Cellular Core
    const coreGeo = new THREE.SphereGeometry(6.2, 32, 32);
    const coreMat = new THREE.MeshStandardMaterial({
      color: 0xe5f1e8,
      emissive: 0x145c46,
      emissiveIntensity: 0.42,
      roughness: 0.28,
      metalness: 0.18,
    });
    coreMatRef.current = coreMat;
    const core = new THREE.Mesh(coreGeo, coreMat);
    mainGroup.add(core);

    // 4. Orbiting Organic Micro-Particles
    const microCount = 36;
    const microGeo = new THREE.BufferGeometry();
    const microPos = new Float32Array(microCount * 3);
    for (let i = 0; i < microCount; i++) {
      const theta = (i / microCount) * Math.PI * 2;
      const radius = 17 + (i % 4) * 2.4;
      microPos[i * 3] = Math.cos(theta) * radius;
      microPos[i * 3 + 1] = Math.sin(theta) * radius;
      microPos[i * 3 + 2] = ((i % 5) - 2) * 2.2;
    }
    microGeo.setAttribute('position', new THREE.BufferAttribute(microPos, 3));
    const microMat = new THREE.PointsMaterial({
      color: 0xd9c6a5,
      size: 1.35,
      transparent: true,
      opacity: 0.85,
    });
    const microOrbit = new THREE.Points(microGeo, microMat);
    mainGroup.add(microOrbit);

    // 5. Balanced Soft Studio Lighting
    const keyLight = new THREE.PointLight(0xffffff, 1.9, 150);
    keyLight.position.set(24, 28, 52);
    scene.add(keyLight);

    const fillLight = new THREE.PointLight(0xd9c6a5, 1.1, 120);
    fillLight.position.set(-28, -18, 35);
    scene.add(fillLight);

    const ambientLight = new THREE.AmbientLight(0x91a99a, 0.95);
    scene.add(ambientLight);

    const clock = new THREE.Clock();
    let animId = 0;
    let inViewport = true;

    const ioObserver =
      typeof IntersectionObserver !== 'undefined'
        ? new IntersectionObserver(
            (entries) => {
              inViewport = entries[0]?.isIntersecting ?? true;
            },
            { threshold: 0.05 }
          )
        : null;
    ioObserver?.observe(mount);

    const animate = () => {
      animId = requestAnimationFrame(animate);
      if (document.hidden || !inViewport) return;
      const delta = clock.getDelta();
      const elapsed = clock.getElapsedTime();

      if (isPlayingRef.current && !prefersReducedMotion) {
        lattice.rotation.y += delta * 0.32;
        lattice.rotation.x += delta * 0.16;
        ring1.rotation.z -= delta * 0.2;
        ring2.rotation.z += delta * 0.14;
        ring3.rotation.z += delta * 0.25;
        microOrbit.rotation.z -= delta * 0.18;
        microOrbit.rotation.y += delta * 0.1;

        const pulse = 1 + Math.sin(elapsed * 2.1) * 0.045;
        core.scale.set(pulse, pulse, pulse);
      }

      // Smooth damped pointer tilt
      mainGroup.rotation.y += (mouseTargetRef.current.x * 0.42 - mainGroup.rotation.y) * 0.06;
      mainGroup.rotation.x += (-mouseTargetRef.current.y * 0.42 - mainGroup.rotation.x) * 0.06;

      renderer.render(scene, camera);
    };

    animate();

    const updateSize = () => {
      if (!mount) return;
      const w = mount.clientWidth || 420;
      camera.aspect = w / height;
      camera.updateProjectionMatrix();
      renderer.setSize(w, height);
    };

    const resizeObserver = typeof ResizeObserver !== 'undefined' ? new ResizeObserver(updateSize) : null;
    resizeObserver?.observe(mount);
    window.addEventListener('resize', updateSize);

    return () => {
      if (animId) cancelAnimationFrame(animId);
      ioObserver?.disconnect();
      resizeObserver?.disconnect();
      window.removeEventListener('resize', updateSize);
      if (mount && renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      ringGeo1.dispose();
      ringMat1.dispose();
      ringGeo2.dispose();
      ringMat2.dispose();
      ringGeo3.dispose();
      ringMat3.dispose();
      crosshairGeoH.dispose();
      crosshairGeoV.dispose();
      lineMat.dispose();
      latticeGeo.dispose();
      latticeMat.dispose();
      coreGeo.dispose();
      coreMat.dispose();
      microGeo.dispose();
      microMat.dispose();
      renderer.dispose();
    };
  }, []);

  useEffect(() => {
    const lattice = latticeMatRef.current;
    const core = coreMatRef.current;
    const ring1 = ringMat1Ref.current;
    const ring2 = ringMat2Ref.current;
    if (!lattice || !core || !ring1 || !ring2) return;

    if (mode === 'aperture') {
      lattice.wireframe = true;
      lattice.color.setHex(0x145c46);
      lattice.opacity = 0.68;
      core.color.setHex(0xe5f1e8);
      core.emissive.setHex(0x145c46);
      ring1.color.setHex(0x145c46);
      ring2.color.setHex(0xa8bfa8);
    } else if (mode === 'dermal') {
      lattice.wireframe = false;
      lattice.color.setHex(0xa8bfa8);
      lattice.opacity = 0.78;
      core.color.setHex(0xe5f1e8);
      core.emissive.setHex(0x194b3b);
      ring1.color.setHex(0x194b3b);
      ring2.color.setHex(0xa8bfa8);
    } else if (mode === 'saliency') {
      lattice.wireframe = true;
      lattice.color.setHex(0xc96a54);
      lattice.opacity = 0.72;
      core.color.setHex(0xc96a54);
      core.emissive.setHex(0xb84234);
      ring1.color.setHex(0xc96a54);
      ring2.color.setHex(0xa8bfa8);
    }
  }, [mode]);

  const handleMouseMove = (e: React.MouseEvent<HTMLDivElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const y = ((e.clientY - rect.top) / rect.height) * 2 - 1;
    mouseTargetRef.current = { x, y };
  };

  const handleMouseLeave = () => {
    mouseTargetRef.current = { x: 0, y: 0 };
  };

  return (
    <div
      className="card-glass"
      style={{
        width: '100%',
        maxWidth: '470px',
        padding: '1.25rem',
        borderRadius: '24px',
        border: '1px solid var(--border-strong)',
        boxShadow: 'var(--shadow-lg)',
        position: 'relative',
        display: 'flex',
        flexDirection: 'column',
        alignItems: 'center',
      }}
      onMouseMove={handleMouseMove}
      onMouseLeave={handleMouseLeave}
    >
      {/* Top Controls Header */}
      <div style={{ width: '100%', display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '0.5rem', gap: '8px', flexWrap: 'wrap' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ width: '8px', height: '8px', borderRadius: '50%', background: 'var(--color-benign)', display: 'inline-block' }} />
          <span style={{ fontSize: '0.78rem', fontWeight: 700, color: 'var(--text-primary)', letterSpacing: '0.04em' }}>
            3D DERMOSCOPY OPTICS
          </span>
        </div>

        <div style={{ display: 'flex', gap: '5px' }}>
          {(
            [
              { id: 'aperture', label: 'Aperture' },
              { id: 'dermal', label: 'Dermal' },
              { id: 'saliency', label: 'Saliency' },
            ] as const
          ).map((item) => {
            const active = mode === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setMode(item.id)}
                style={{
                  padding: '4px 10px',
                  fontSize: '0.74rem',
                  fontWeight: active ? 700 : 600,
                  borderRadius: '8px',
                  border: active ? '1px solid var(--accent-primary)' : '1px solid var(--border-subtle)',
                  background: active ? 'var(--accent-lavender)' : 'transparent',
                  color: active ? 'var(--accent-primary)' : 'var(--text-secondary)',
                  cursor: 'pointer',
                }}
              >
                {item.label}
              </button>
            );
          })}
        </div>
      </div>

      {/* 3D Canvas Mount */}
      <div
        ref={mountRef}
        style={{
          width: '100%',
          height: '340px',
          cursor: 'grab',
          position: 'relative',
        }}
        title="Interactive 3D Dermatology Lens — Move pointer to inspect depth"
      />

      {/* Bottom Telemetry Bar */}
      <div
        style={{
          width: '100%',
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '9px 14px',
          borderRadius: '12px',
          background: 'var(--bg-surface-subtle)',
          border: '1px solid var(--border-subtle)',
          fontSize: '0.76rem',
          color: 'var(--text-secondary)',
          gap: '8px',
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Eye size={13} color="var(--accent-primary)" />
          <span>Polarized Lens</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '6px' }}>
          <Layers size={13} color="var(--accent-coral)" />
          <span>224×224 RGB Tensor</span>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: '8px' }}>
          <span style={{ display: 'inline-flex', alignItems: 'center', gap: '4px' }}>
            <Sparkles size={12} color="var(--accent-primary)" /> Grad-CAM
          </span>
          <button
            type="button"
            onClick={() => setIsPlaying(!isPlaying)}
            style={{
              background: 'var(--bg-surface)',
              border: '1px solid var(--border-subtle)',
              borderRadius: '6px',
              color: 'var(--text-primary)',
              cursor: 'pointer',
              display: 'inline-flex',
              alignItems: 'center',
              justifyContent: 'center',
              padding: '4px',
            }}
            aria-label={isPlaying ? 'Pause 3D rotation' : 'Resume 3D rotation'}
            title={isPlaying ? 'Pause 3D rotation' : 'Resume 3D rotation'}
          >
            {isPlaying ? <Pause size={12} /> : <Play size={12} />}
          </button>
        </div>
      </div>
    </div>
  );
};
