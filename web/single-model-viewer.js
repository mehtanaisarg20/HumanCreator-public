import * as GaussianSplats3D from '/gaussian-splats-3d/build/gaussian-splats-3d.module.js';

const host = document.getElementById('viewer');
const status = document.getElementById('status');
const project = new URLSearchParams(location.search).get('project');

if (!project) {
  status.classList.add('error');
  status.innerHTML = '<strong>No project selected</strong>Open this viewer from a HumanCreator project.';
} else {
  const viewer = new GaussianSplats3D.Viewer({
    rootElement: host,
    cameraUp: [0, 1, 0],
    initialCameraPosition: [0, 0.9, 3.2],
    initialCameraLookAt: [0, 0.9, 0],
    selfDrivenMode: true,
    useBuiltInControls: true,
    dynamicScene: false,
    antialiased: true,
    integerBasedSort: false,
    sphericalHarmonicsDegree: 2,
  });
  viewer.addSplatScene(`/api/projects/${encodeURIComponent(project)}/lhm-artifact`, {
    format: GaussianSplats3D.SceneFormat.Ply,
    splatAlphaRemovalThreshold: 3,
    showLoadingUI: true,
    progressiveLoad: false,
  }).then(() => {
    status.innerHTML = '<strong>One 3D model loaded</strong>Head, neck, hair, and body use one topology-preserving Gaussian artifact. Drag continuously through 360°; no second face object or angle-specific image is loaded.';
    viewer.start();
  }).catch((error) => {
    status.classList.add('error');
    status.innerHTML = `<strong>Model not available</strong>${String(error?.message || error)}`;
  });
}
