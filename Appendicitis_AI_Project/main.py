import os

print("Appendicitis AI Project")
print("1. Train GAN")
print("2. Generate GAN Samples")
print("3. Train Classifier")
print("4. Evaluate Classifier")
print("5. Run Streamlit App")

choice = input("Enter choice (1–5): ")

if choice == "1":
    os.system("cd gan && python train_gan.py")

elif choice == "2":
    os.system("cd gan && python generate_samples.py")

elif choice == "3":
    os.system("cd classifier && python train_classifier.py")

elif choice == "4":
    os.system("cd classifier && python evaluate.py")

elif choice == "5":
    os.system("cd deployment && streamlit run app.py")

else:
    print("Invalid choice")
