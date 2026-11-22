---
name: threejs-scene
description: One self-contained HTML file with a Three.js scene, written in a single reply. Use when asked for a 3D scene, model or animation as an HTML page.
---
If you think first, keep it to the layout and a parts list; do not draft code there. Then reply with one ```html block holding the whole page and stop: no second version, no explanation after it.

- Load Three.js in one `<script type="module">`: `import * as THREE from 'https://cdnjs.cloudflare.com/ajax/libs/three.js/0.160.0/three.module.min.js';` No addons, no `examples/jsm`, no other files, textures or fonts.
- Order: renderer (antialias, setPixelRatio, setSize to the window, append canvas), scene and background, PerspectiveCamera, hemisphere and directional light, a ground, then the objects, then controls, resize handler, animate loop.
- Build objects from primitives (Box, Cylinder, Sphere, Cone, Torus, Lathe, Extrude, Tube) grouped in `THREE.Group`s with named helper functions; reuse geometries and materials; use loops for repeated parts instead of writing each one out.
- Orbit by hand: pointer drag changes two angles, wheel changes the radius (clamped), the camera is placed on the sphere and `lookAt` the target each frame.
- Keep it to what the request names. Close every bracket, then `</script></body></html>`.
