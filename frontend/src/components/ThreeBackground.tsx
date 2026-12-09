import React, { useEffect, useRef } from 'react';
import * as THREE from 'three';

interface ThreeBackgroundProps {
  theme?: 'light' | 'dark';
  subtleMode?: boolean;
}

export const ThreeBackground: React.FC<ThreeBackgroundProps> = ({ theme = 'light', subtleMode = false }) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const particleMatRef = useRef<THREE.PointsMaterial | null>(null);
  const lineMatRef = useRef<THREE.LineBasicMaterial | null>(null);

  useEffect(() => {
    const mount = mountRef.current;
    if (!mount) return;

    const prefersReducedMotion =
      typeof window !== 'undefined' &&
      window.matchMedia &&
      window.matchMedia('(prefers-reduced-motion: reduce)').matches;

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(55, window.innerWidth / window.innerHeight, 1, 1000);
    camera.position.z = 240;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({
        alpha: true,
        antialias: true,
        powerPreference: 'low-power',
      });
    } catch {
      return;
    }
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
    mount.appendChild(renderer.domElement);

    // Organic cellular/botanical floating particles (lighter count off-landing for UI responsiveness)
    const particleCount = subtleMode ? 58 : 110;
    const geometry = new THREE.BufferGeometry();
    const positions = new Float32Array(particleCount * 3);
    const colors = new Float32Array(particleCount * 3);
    const velocities: { x: number; y: number; z: number; phase: number }[] = [];

    const palette = [
      new THREE.Color(0x2bb686), // Deep Emerald
      new THREE.Color(0x173f35), // Dark Forest Green
      new THREE.Color(0xc87f5f), // Muted Copper
      new THREE.Color(0xc79a5e), // Warm Bronze
      new THREE.Color(0x9c68a8), // Rich Plum
    ];

    for (let i = 0; i < particleCount; i++) {
      positions[i * 3] = (Math.random() - 0.5) * 440;
      positions[i * 3 + 1] = (Math.random() - 0.5) * 320;
      positions[i * 3 + 2] = (Math.random() - 0.5) * 180;

      const c = palette[i % palette.length];
      colors[i * 3] = c.r;
      colors[i * 3 + 1] = c.g;
      colors[i * 3 + 2] = c.b;

      velocities.push({
        x: (Math.random() - 0.5) * 0.14,
        y: (Math.random() - 0.5) * 0.14,
        z: (Math.random() - 0.5) * 0.08,
        phase: Math.random() * Math.PI * 2,
      });
    }

    geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));

    const particleMaterial = new THREE.PointsMaterial({
      size: 3.4,
      vertexColors: true,
      transparent: true,
      opacity: theme === 'dark' ? 0.52 : 0.42,
    });
    particleMatRef.current = particleMaterial;

    const particles = new THREE.Points(geometry, particleMaterial);
    scene.add(particles);

    const lineMaterial = new THREE.LineBasicMaterial({
      color: theme === 'dark' ? 0x91a99a : 0x244b3c,
      transparent: true,
      opacity: theme === 'dark' ? 0.12 : 0.08,
    });
    lineMatRef.current = lineMaterial;

    const linesGeometry = new THREE.BufferGeometry();
    const linePositions = new Float32Array(particleCount * particleCount * 6);
    linesGeometry.setAttribute('position', new THREE.BufferAttribute(linePositions, 3));
    const lines = new THREE.LineSegments(linesGeometry, lineMaterial);
    scene.add(lines);

    let animationFrameId = 0;
    let isVisible = true;
    let tick = 0;

    const handleVisibility = () => {
      isVisible = !document.hidden;
    };
    document.addEventListener('visibilitychange', handleVisibility);

    const renderFrame = () => {
      const pos = geometry.attributes.position.array as Float32Array;
      let lineVertexIdx = 0;

      if (!prefersReducedMotion) {
        tick += 0.008;
        for (let i = 0; i < particleCount; i++) {
          pos[i * 3] += velocities[i].x + Math.sin(tick + velocities[i].phase) * 0.03;
          pos[i * 3 + 1] += velocities[i].y + Math.cos(tick + velocities[i].phase) * 0.03;
          pos[i * 3 + 2] += velocities[i].z;

          if (pos[i * 3] < -230 || pos[i * 3] > 230) velocities[i].x *= -1;
          if (pos[i * 3 + 1] < -170 || pos[i * 3 + 1] > 170) velocities[i].y *= -1;
          if (pos[i * 3 + 2] < -110 || pos[i * 3 + 2] > 110) velocities[i].z *= -1;
        }
      }

      for (let i = 0; i < particleCount; i++) {
        for (let j = i + 1; j < particleCount; j++) {
          const dx = pos[i * 3] - pos[j * 3];
          const dy = pos[i * 3 + 1] - pos[j * 3 + 1];
          const dz = pos[i * 3 + 2] - pos[j * 3 + 2];
          const distSq = dx * dx + dy * dy + dz * dz;

          if (distSq < 2600) {
            linePositions[lineVertexIdx++] = pos[i * 3];
            linePositions[lineVertexIdx++] = pos[i * 3 + 1];
            linePositions[lineVertexIdx++] = pos[i * 3 + 2];

            linePositions[lineVertexIdx++] = pos[j * 3];
            linePositions[lineVertexIdx++] = pos[j * 3 + 1];
            linePositions[lineVertexIdx++] = pos[j * 3 + 2];
          }
        }
      }

      geometry.attributes.position.needsUpdate = true;
      linesGeometry.setDrawRange(0, lineVertexIdx / 3);
      linesGeometry.attributes.position.needsUpdate = true;

      if (!prefersReducedMotion) {
        scene.rotation.y += 0.00035;
        scene.rotation.x += 0.00018;
      }

      renderer.render(scene, camera);
    };

    const animate = () => {
      animationFrameId = requestAnimationFrame(animate);
      if (!isVisible) return;
      renderFrame();
    };

    if (prefersReducedMotion) {
      renderFrame();
    } else {
      animate();
    }

    const handleResize = () => {
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
      if (prefersReducedMotion) renderFrame();
    };
    window.addEventListener('resize', handleResize);

    return () => {
      if (animationFrameId) cancelAnimationFrame(animationFrameId);
      document.removeEventListener('visibilitychange', handleVisibility);
      window.removeEventListener('resize', handleResize);
      if (mount && renderer.domElement.parentNode === mount) {
        mount.removeChild(renderer.domElement);
      }
      geometry.dispose();
      particleMaterial.dispose();
      lineMaterial.dispose();
      linesGeometry.dispose();
      renderer.dispose();
    };
  }, [subtleMode]);

  useEffect(() => {
    if (particleMatRef.current) {
      particleMatRef.current.opacity = theme === 'dark' ? (subtleMode ? 0.34 : 0.52) : (subtleMode ? 0.28 : 0.44);
    }
    if (lineMatRef.current) {
      lineMatRef.current.color.setHex(theme === 'dark' ? 0xa8bfa8 : 0x145c46);
      lineMatRef.current.opacity = theme === 'dark' ? (subtleMode ? 0.08 : 0.13) : (subtleMode ? 0.05 : 0.09);
    }
  }, [theme, subtleMode]);

  return (
    <div
      ref={mountRef}
      aria-hidden="true"
      style={{
        position: 'fixed',
        inset: 0,
        width: '100%',
        height: '100%',
        zIndex: 0,
        pointerEvents: 'none',
        overflow: 'hidden',
        opacity: 0.85,
      }}
    />
  );
};
