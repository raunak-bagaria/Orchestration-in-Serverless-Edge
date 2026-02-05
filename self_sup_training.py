class ContrastiveLoss(nn.Module):
    """
    Contrastive learning: nodes with similar resource states 
    should have similar embeddings
    """
    def __init__(self, temperature=0.07):
        super().__init__()
        self.temperature = temperature
    
    def forward(self, embeddings, similarity_matrix):
        """
        Args:
            embeddings: [N, D]
            similarity_matrix: [N, N] - ground truth similarity
        """
        # Normalize embeddings
        embeddings = F.normalize(embeddings, dim=-1)
        
        # Compute pairwise similarities
        sim = torch.matmul(embeddings, embeddings.t()) / self.temperature
        
        # Contrastive loss
        loss = F.cross_entropy(sim, similarity_matrix)
        return loss

# Define similarity based on:
# 1. Services that call each other frequently → similar
# 2. Services on same machine → similar
# 3. Machines in same failure domain → similar