import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, BatchNorm
from torch_geometric.data import Data
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import matplotlib.pyplot as plt
import networkx as nx
from sklearn.decomposition import PCA
import os

# Configuration
CONFIG = {
    'embedding_model': 'all-MiniLM-L6-v2',
    'csv_path': 'Casual.csv',  # Update this if running locally
    'gcn': {
        'hidden1': 128,
        'hidden2': 64,
        'hidden3': 48,
        'output_dim': 32,
        'use_attention': True
    },
    'training': {
        'epochs': 300,
        'lr': 0.0035,
        'dropout': 0.35
    },
    'thresholds': {
        'graph': 0.7,
        'new_user': 0.6
    },
    'save_path': 'final_enhanced_gcn_model.pth'  # Use relative path for local use
}

# --- Load and preprocess dataset ---
def load_dataset(path):
    df = pd.read_csv(path).fillna('')
    df['full_text'] = df.astype(str).agg(' | '.join, axis=1)
    return df

# --- Compute sentence embeddings ---
def compute_embeddings(text_list):
    model = SentenceTransformer(CONFIG['embedding_model'])
    embeddings = model.encode(text_list, show_progress_bar=True)
    return torch.tensor(embeddings, dtype=torch.float), model

# --- Build graph from cosine similarities ---
def build_graph(embeddings, threshold):
    sim = cosine_similarity(embeddings)
    edges = [(i, j) for i in range(len(sim)) for j in range(len(sim)) if i != j and sim[i][j] > threshold]
    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
    return edge_index

# --- GCN or GAT Model ---
class EnhancedGCN(torch.nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        cfg = CONFIG['gcn']
        d = CONFIG['training']['dropout']
        self.use_attention = cfg['use_attention']

        if self.use_attention:
            self.conv1 = GATConv(input_dim, cfg['hidden1'])
            self.conv2 = GATConv(cfg['hidden1'], cfg['hidden2'])
            self.conv3 = GATConv(cfg['hidden2'], cfg['hidden3'])
            self.conv4 = GATConv(cfg['hidden3'], cfg['output_dim'])
        else:
            self.conv1 = GCNConv(input_dim, cfg['hidden1'])
            self.bn1 = BatchNorm(cfg['hidden1'])
            self.conv2 = GCNConv(cfg['hidden1'], cfg['hidden2'])
            self.bn2 = BatchNorm(cfg['hidden2'])
            self.conv3 = GCNConv(cfg['hidden2'], cfg['hidden3'])
            self.bn3 = BatchNorm(cfg['hidden3'])
            self.conv4 = GCNConv(cfg['hidden3'], cfg['output_dim'])

        self.dropout = torch.nn.Dropout(d)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        if not self.use_attention: x = self.bn1(x)
        x = self.dropout(x)

        x = F.relu(self.conv2(x, edge_index))
        if not self.use_attention: x = self.bn2(x)
        x = self.dropout(x)

        x = F.relu(self.conv3(x, edge_index))
        if not self.use_attention: x = self.bn3(x)
        x = self.dropout(x)

        return self.conv4(x, edge_index)

# --- Training ---
def train_model(model, data):
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['training']['lr'])
    for epoch in range(CONFIG['training']['epochs']):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        out_norm = F.normalize(out, p=2, dim=1)
        sim_matrix = torch.matmul(out_norm, out_norm.T)
        identity = torch.eye(sim_matrix.size(0), device=sim_matrix.device)
        loss = -torch.sum(sim_matrix * identity) + torch.sum(sim_matrix * (1 - identity)) / (sim_matrix.numel() - sim_matrix.size(0))
        loss.backward()
        optimizer.step()
        if epoch % 10 == 0:
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")
    torch.save(model.state_dict(), CONFIG['save_path'])
    print(f"Model saved to {CONFIG['save_path']}")

# --- Recommend ---
def recommend(model, data, new_texts, encoder, device):
    existing = data.x.cpu().numpy()
    new_embed_np = encoder.encode(new_texts)
    new_tensor = torch.tensor(new_embed_np, dtype=torch.float).to(device)

    sim = cosine_similarity(new_embed_np, existing)
    edges = [(i, len(existing)) for i in range(len(existing)) if sim[0][i] > CONFIG['thresholds']['new_user']]
    edges += [(len(existing), i) for i in range(len(existing)) if sim[0][i] > CONFIG['thresholds']['new_user']]

    if not edges:
        print("No edges were formed with the new user.")
        return

    edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous().to(device)
    new_data = Data(x=torch.cat([data.x, new_tensor], dim=0), edge_index=edge_index)

    model.eval()
    with torch.no_grad():
        all_embeddings = F.normalize(model(new_data.x, new_data.edge_index), p=2, dim=1)

    scores = torch.matmul(all_embeddings, all_embeddings.T)
    top = torch.topk(scores[-1], 6).indices.tolist()
    recommended = [i for i in top if i != len(existing)][:5]
    print(f"Recommended connections: {recommended}")
    visualize(new_data, all_embeddings)

# --- Visualization ---
def visualize(data, embeddings):
    print("Visualizing in 2D...")
    G = nx.Graph()
    for i in range(data.x.size(0)):
        G.add_node(i)
    for edge in data.edge_index.t().cpu().numpy():
        G.add_edge(edge[0], edge[1])
    nx.draw(G, nx.spring_layout(G, seed=42), with_labels=True, node_color='skyblue', node_size=500)
    plt.title("2D Graph")
    plt.show()

    print("Visualizing in 3D...")
    reduced = PCA(n_components=3).fit_transform(embeddings.cpu().numpy())
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(111, projection='3d')
    ax.scatter(reduced[:, 0], reduced[:, 1], reduced[:, 2], c='blue', s=100)
    for edge in data.edge_index.t().cpu().numpy():
        ax.plot([reduced[edge[0], 0], reduced[edge[1], 0]],
                [reduced[edge[0], 1], reduced[edge[1], 1]],
                [reduced[edge[0], 2], reduced[edge[1], 2]], c='gray', alpha=0.6)
    plt.title("3D Graph")
    plt.show()

# --- Main ---
def main():
    df = load_dataset(CONFIG['csv_path'])
    x, encoder = compute_embeddings(df['full_text'].tolist())
    edge_index = build_graph(x.numpy(), CONFIG['thresholds']['graph'])

    data = Data(x=x, edge_index=edge_index)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data = data.to(device)

    model = EnhancedGCN(input_dim=x.shape[1]).to(device)
    train_model(model, data)

    new_user_texts =  [
    "UX Researcher | Bangalore | Attending design and product events | Figma, Miro, Notion | Curious about Web3 and user behavior | Available for mentorship and collaborative projects | Loves coffee chats about design psychology"
]

    recommend(model, data, new_user_texts, encoder, device)

if __name__ == '__main__':
    main()
