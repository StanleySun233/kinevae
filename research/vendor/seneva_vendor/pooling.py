import torch


def pool_x(cluster, x, batch, reduction):
    count = int(cluster.max()) + 1
    indices = cluster[:, None].expand_as(x)
    output = x.new_zeros(count, x.shape[-1]).scatter_reduce(0, indices, x, reduction, include_self=False)
    output_batch = batch.new_zeros(count).scatter(0, cluster, batch)
    return output, output_batch


def avg_pool_x(cluster, x, batch):
    return pool_x(cluster, x, batch, "mean")


def max_pool_x(cluster, x, batch):
    return pool_x(cluster, x, batch, "amax")
