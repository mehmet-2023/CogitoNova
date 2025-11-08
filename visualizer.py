"""
CogitoNova - Sinir Ağı Görselleştirme
"""

import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import networkx as nx
from config import STATIC_DIR


def draw_network(activations, agent, turn):
    """
    Sinir ağı aktivasyonlarını görselleştir
    """
    try:
        plt.figure(figsize=(8, 5), facecolor="#0a0a0a")
        ax = plt.gca()
        ax.set_facecolor("#0a0a0a")
        
        # Graph oluştur
        G = nx.DiGraph()
        
        # Katmanlar
        layers = ["Input", "L1", "L2", "Attention", "Output"]
        nodes_per_layer = [3, 5, 5, 3, 2]
        
        pos = {}
        colors = []
        sizes = []
        
        # Node'ları oluştur
        for i, (layer, count) in enumerate(zip(layers, nodes_per_layer)):
            x = i * 1.5
            for j in range(count):
                node = f"{layer}_{j}"
                G.add_node(node)
                
                # Pozisyon
                pos[node] = (x, j - count/2 + 0.5)
                
                # Aktivasyon değeri
                activation = 0.4
                if layer in activations and activations[layer]:
                    recent = [a for a in activations[layer][-5:] if not np.isnan(a)]
                    if recent:
                        activation = np.mean(recent)
                
                # Random varyasyon ekle
                activation = np.clip(activation + random.uniform(-0.15, 0.15), 0, 1)
                
                colors.append(activation)
                sizes.append(250 + 550 * activation)
        
        # Edge'leri oluştur
        for i in range(len(layers) - 1):
            layer_nodes = [n for n in G.nodes if layers[i] in n]
            next_layer_nodes = [n for n in G.nodes if layers[i+1] in n]
            
            for n1 in layer_nodes:
                for n2 in next_layer_nodes:
                    G.add_edge(n1, n2, weight=0.5)
        
        # Çiz
        nx.draw(
            G, pos,
            node_color=colors,
            node_size=sizes,
            cmap=plt.cm.plasma,
            edge_color="#333",
            alpha=0.85,
            with_labels=False,
            arrows=False,
            width=0.5
        )
        
        # Başlık ve bilgi
        plt.title(f"{agent} Neural Activity – Turn {turn}", 
                 color="#0ff", fontsize=14, fontweight='bold')
        
        plt.text(
            0.02, 0.02,
            "Falcon-7B | 4-bit Quantized",
            transform=ax.transAxes,
            fontsize=8,
            color="#0f0",
            bbox=dict(boxstyle="round", facecolor="#000", alpha=0.8)
        )
        
        ax.axis("off")
        
        # Kaydet
        path = f"{STATIC_DIR}/{agent}_latest.png"
        plt.savefig(path, dpi=110, facecolor="#0a0a0a", bbox_inches="tight")
        plt.close('all')
        
    except Exception as e:
        print(f"[VISUALIZER ERROR] {e}")
        pass
