import matplotlib.pyplot as plt

# Updated performance metrics
metrics = ['Accuracy', 'Precision', 'Recall']
values = [0.85, 0.90, 0.90]   # Precision changed from 0.8 → 0.9

plt.figure(figsize=(5,4))
bars = plt.bar(metrics, values)

plt.ylim(0, 1.0)
plt.ylabel('Metrics')
plt.title('Voice Modality: Performance Metrics')

# Optional: show values on top of bars
for bar in bars:
    plt.text(bar.get_x() + bar.get_width()/2,
             bar.get_height() + 0.01,
             f"{bar.get_height():.2f}",
             ha='center', va='bottom')

plt.show()
