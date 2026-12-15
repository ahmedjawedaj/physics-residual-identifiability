// WebGL does not exist in jsdom. The 3D scene is replaced by a stub that renders nothing so the rest of the page can be tested.
export default function Scene() { return <div data-testid="scene-stub" />; }
