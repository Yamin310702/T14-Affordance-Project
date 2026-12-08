"""Unchanged OpenAD point-feature extraction, isolated for E19."""
def point_features(model, xyz):
    """OpenAD PN2 geometry path through the learned point feature projection."""
    import torch
    xyz = xyz.contiguous()
    l0_xyz = xyz
    l0_points = xyz
    l1_xyz, l1_points = model.sa1(l0_xyz, l0_points)
    l2_xyz, l2_points = model.sa2(l1_xyz, l1_points)
    l3_xyz, l3_points = model.sa3(l2_xyz, l2_points)
    l2_points = model.fp3(l2_xyz, l3_xyz, l2_points, l3_points)
    l1_points = model.fp2(l1_xyz, l2_xyz, l1_points, l2_points)
    l0_points = model.fp1(l0_xyz, l1_xyz, torch.cat([l0_xyz, l0_points], 1), l1_points)
    l0_points = model.bn1(model.conv1(l0_points))
    return l0_points.permute(0, 2, 1).float()
