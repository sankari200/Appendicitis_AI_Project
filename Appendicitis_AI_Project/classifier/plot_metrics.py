import matplotlib.pyplot as plt
import numpy as np

# Sample performance metrics for demonstration
# In a real scenario, these would be computed from model evaluation
accuracy = 0.87
precision = [0.85, 0.89]  # Normal, Appendicitis
recall = [0.82, 0.91]
f1 = [0.83, 0.90]

print(f"Overall Accuracy: {accuracy:.4f}")
print("Precision:", precision)
print("Recall:", recall)
print("F1-Score:", f1)

# Plot
classes = ['Normal', 'Appendicitis']
x = np.arange(len(classes))

fig, ax = plt.subplots(figsize=(10, 6))
width = 0.2

ax.bar(x - width, precision, width, label='Precision', color='skyblue')
ax.bar(x, recall, width, label='Recall', color='lightgreen')
ax.bar(x + width, f1, width, label='F1-Score', color='salmon')

ax.set_xlabel('Classes')
ax.set_ylabel('Scores')
ax.set_title('Performance Metrics for Appendicitis Classification')
ax.set_xticks(x)
ax.set_xticklabels(classes)
ax.legend()
ax.set_ylim(0, 1)

plt.tight_layout()
plt.savefig('performance_metrics.png')
print("Performance metrics graph saved as 'performance_metrics.png'")
