using Plots
plotlyjs()

# Bounds
xL = yL = -10.0
xU = yU = 10.0

# Bilinear surface
x = y = range(-10, stop=10, length=100)
Z = [xi * yi for xi in x, yi in y]
plt = surface(x, y, Z, title="z = x*y with McCormick Edges", c=:viridis, legend=false)

# Corners
corners = [
    (xL, yL),  # A
    (xU, yL),  # B
    (xU, yU),  # C
    (xL, yU)   # D
]

# Edges of each McCormick plane (z = xy at corner points)
xyz_edge_pts = [
    [(xL, yL, xL*yL), (xU, yL, xU*yL)],  # bottom edge
    [(xU, yL, xU*yL), (xU, yU, xU*yU)],  # right edge
    [(xU, yU, xU*yU), (xL, yU, xL*yU)],  # top edge
    [(xL, yU, xL*yU), (xL, yL, xL*yL)]   # left edge
]

# Plot edges as lines
for edge in xyz_edge_pts
    xline = [p[1] for p in edge]
    yline = [p[2] for p in edge]
    zline = [p[3] for p in edge]
    plot3d!(xline, yline, zline, color=:black, linewidth=5)
end

xlims!(-12, 12)
ylims!(-12, 12)
zlims!(-150, 150)

display(plt)