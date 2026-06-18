import matplotlib
matplotlib.use('Agg')  # Mode non-interactif
import matplotlib.pyplot as plt
import numpy as np
import os

# Tes métriques réelles
metrics = {
    'Dice Score': 0.8317,
    'IoU': 0.7119,
    'Sensibilité': 0.84,
    'Spécificité': 0.998
}

# Créer le dossier de sortie
output_dir = 'static/images'
os.makedirs(output_dir, exist_ok=True)

# ──────────────────────────────────────────────────────────────
# Graphique 1 : Barres des métriques
# ──────────────────────────────────────────────────────────────

print("Création du graphique en barres...")

names = list(metrics.keys())
values = list(metrics.values())
colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D']

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.bar(names, values, color=colors, edgecolor='black', linewidth=1.5)

# Ajouter les valeurs sur les barres
for bar, value in zip(bars, values):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{value:.4f}',
            ha='center', va='bottom', fontsize=12, fontweight='bold')

ax.set_ylabel('Score', fontsize=12, fontweight='bold')
ax.set_title('Performance du modèle de segmentation\nAttention U-Net 3D avec Transfer Learning', 
             fontsize=14, fontweight='bold', pad=20)
ax.set_ylim(0, 1.1)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

plt.tight_layout()

# Sauvegarder
output_path1 = os.path.join(output_dir, 'metrics_bar_chart.png')
plt.savefig(output_path1, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"✓ Graphique 1 sauvegardé : {output_path1}")

# ──────────────────────────────────────────────────────────────
# Graphique 2 : Radar chart
# ──────────────────────────────────────────────────────────────

print("Création du radar chart...")

fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(projection='polar'))

categories = list(metrics.keys())
values = list(metrics.values())

# Fermer le graphique
values_plot = values + [values[0]]
angles = np.linspace(0, 2 * np.pi, len(categories), endpoint=False).tolist()
angles += angles[:1]

ax.fill(angles, values_plot, color='#2E86AB', alpha=0.25)
ax.plot(angles, values_plot, color='#2E86AB', linewidth=2, linestyle='solid')

# Ajouter les points et valeurs
for angle, value, category in zip(angles[:-1], values, categories):
    ax.plot(angle, value, 'o', color='#C73E1D', markersize=8)
    ax.text(angle, value + 0.05, f'{value:.3f}', 
            ha='center', va='center', fontsize=10, fontweight='bold')

ax.set_xticks(angles[:-1])
ax.set_xticklabels(categories, fontsize=11, fontweight='bold')
ax.set_ylim(0, 1)
ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=8)
ax.set_title('Performance du modèle de segmentation', 
             fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()

# Sauvegarder
output_path2 = os.path.join(output_dir, 'metrics_radar_chart.png')
plt.savefig(output_path2, dpi=300, bbox_inches='tight')
plt.close(fig)

print(f"✓ Graphique 2 sauvegardé : {output_path2}")

print("\n" + "="*60)
print("TOUS LES GRAPHIQUES ONT ÉTÉ CRÉÉS AVEC SUCCÈS !")
print("="*60)
print(f"Emplacement : {os.path.abspath(output_dir)}")