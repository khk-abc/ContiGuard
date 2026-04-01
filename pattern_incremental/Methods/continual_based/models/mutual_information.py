import torch

class KnnMutualInformation(torch.nn.Module):
    """
    KnnMutualInformation is a PyTorch module that calculates the K-nearest neighbors
    mutual information between two tensors.

    Args:
        nNeighbours (int): The number of nearest neighbors to consider.

    Raises:
        ValueError: If nNeighbours is not a strictly positive integer.

    Attributes:
        nNeighbours (int): The number of nearest neighbors to consider.

    Methods:
        forward(x, y): Calculates the K-nearest neighbors mutual information between tensors
        x and y.

    """

    def __init__(
        self,
        nNeighbours: int,
    ):
        super().__init__()
        if not isinstance(nNeighbours, int) or nNeighbours <= 0:
            raise ValueError("nNeighbours must be a strictly positive integer")
        self.nNeighbours = nNeighbours

    def forward(self, x, y):
        """
        Calculates the K-nearest neighbors mutual information between tensors x and y.

        Args:
            x (torch.Tensor): The input tensor x (B,C,H,W).
            y (torch.Tensor): The input tensor y (B,C,H,W).

        Returns:
            torch.Tensor: The channel-wise mutual information between x and y (B,C).

        Raises:
            AssertionError: If x and y do not have the same shape.

        """
        assert x.shape == y.shape, "Tensor x and y must have the same shape"

        if x.dim()==2:
            x = x.unsqueeze(dim=1).unsqueeze(dim=1) # bz,dim->bz,1,1,dim
            y = y.unsqueeze(dim=1).unsqueeze(dim=1) # bz,dim->bz,1,1,dim


        BC, HW = x.size(0) * x.size(1), x.size(2) * x.size(3)
        zNormXy = torch.cdist(*2 * [torch.stack([d.reshape(BC, HW, 1) for d in (x, y)])], p=1)

        # We can't use p=torch.inf as we need individually the distances for each dimension
        eps = (
            zNormXy.max(dim=0)
            .values.topk(self.nNeighbours + 1, dim=-1, largest=False)
            .values[:, :, -1:]
        )

        tmp = torch.digamma(torch.tensor([self.nNeighbours, HW])).sum() - (torch.digamma((zNormXy < eps.unsqueeze(0)).sum(dim=-1)).sum(dim=0)).mean(dim=-1)

        tmp = tmp.reshape(x.size(0), x.size(1))

        return tmp.clamp(min=0,)



if __name__=="__main__":
    import torch.nn.functional as F

    x = torch.randn(32, 768).to("cuda:0")
    y = torch.randn(32, 768).to("cuda:0")

    model = torch.nn.Linear(768,768).to("cuda:0")
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-4)

    knnmi = KnnMutualInformation(nNeighbours=5)
    while True:
        mi_loss = knnmi(x,model(y))

        # mi_loss = kde_mi(x,y)
        print(mi_loss)

        mi_loss.clamp_(min=1e-3)
        mi_loss = F.relu(-torch.log(mi_loss+1e-12)).mean()

        optimizer.zero_grad()

        mi_loss.backward()

        optimizer.step()

        print(mi_loss)