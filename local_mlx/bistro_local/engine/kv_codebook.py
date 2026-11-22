"""Lloyd–Max levels shared by the MLX and Torch PolarQuant references."""

# Lloyd–Max levels for a unit-variance normal, the high-dimensional PolarQuant limit.
_CENTROIDS = {
    2: (-1.5104186, -.4527800, .4527800, 1.5104186),
    3: (-2.151946, -1.343909, -.756005, -.245094, .245094, .756005, 1.343909, 2.151946),
    4: (-2.732589, -2.069017, -1.618047, -1.256231, -.942340, -.656759, -.388048, -.128395,
         .128395, .388048, .656759, .942340, 1.256231, 1.618047, 2.069017, 2.732589),
}


def centroid_values(bits):
    return _CENTROIDS[bits]
