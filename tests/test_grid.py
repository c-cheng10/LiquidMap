import numpy as np

from liquidmap.grid import VoxelGrid, frame_voxels, metrics, neighbours, pixel_rays

K = np.array([[50.0, 0, 32], [0, 50.0, 24], [0, 0, 1]])
W, H = 64, 48


def scene(block_x):
    """Camera at origin looking +z at a wall at 2 m; a block at 1 m covering columns block_x..+10."""
    depth = np.full((H, W), 2.0, np.float32)
    mover = np.zeros((H, W), bool)
    depth[18:30, block_x:block_x + 10] = 1.0
    mover[18:30, block_x:block_x + 10] = True
    return depth, mover


def run(**decay):
    g = VoxelGrid([-1.5, -1.5, 0], [1.5, 1.5, 2.5], voxel=0.05, **decay)
    rays, u, v = pixel_rays(K, None, W, H, 1)
    for k, bx in enumerate([5] * 10 + [45] * 30):   # block sits left, then jumps right
        depth, mover = scene(bx)
        fv = frame_voxels(g, depth, mover, np.eye(4), rays, u, v)
        g.integrate(k / 30, fv)
    return g, metrics(g, fv, k / 30, neighbours(g, fv["cur_mover"]))


def test_ghost_without_decay_and_oracle_clears_it():
    # the wall behind the old block position is seen, so carving alone can clear part of the ghost;
    # remove carving to isolate decay: the old block's voxels are never observed again
    g_none, m_none = run(l_miss=0.0)
    g_orc, m_orc = run(l_miss=0.0, mover_half_life=0.05)
    assert m_none["ghost"] > 0 and m_none["ghost_ratio"] > 0.005
    assert m_orc["ghost"] == 0
    assert m_orc["static_recall"] == 1.0     # oracle keeps the static wall


def test_carving_clears_ghost_when_background_is_seen():
    assert run()[1]["ghost"] == 0
