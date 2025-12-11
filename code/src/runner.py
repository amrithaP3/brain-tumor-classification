import torch
from torch import optim
from src.model import TumorNet
from src.image_loader import train_loader, test_loader

def train_epoch(model, train_loader, optimizer, device):
    model.train()
    total_loss = 0

    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = model.compute_loss(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    train_loss = total_loss / len(train_loader)

    return train_loss

def evaluate(model, test_loader, device):
    model.eval()
    total_loss = 0
    correct = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = model.compute_loss(outputs, labels)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
    
    accuracy = correct / len(test_loader.dataset)
    test_loss = total_loss / len(test_loader)

    return test_loss, accuracy

def run_training_loop(model, train_loader, test_loader, optimizer, scheduler, device, num_epochs=25, path='best_model.pth'):
    best_accuracy = 0.0
    for epoch in range(num_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, device)
        test_loss, test_accuracy = evaluate(model, test_loader, device)
        scheduler.step()

        print(f'Epoch {epoch+1}, '
              f'Train Loss: {train_loss:.4f}, '
              f'Test Loss: {test_loss:.4f}, '
              f'Test Accuracy: {test_accuracy:.4f}')
        
        # Save model with best accuracy
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy

            info = {
                'model_state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'accuracy': best_accuracy
            }

            torch.save(info, path)
            print(f'Best model saved with accuracy: {best_accuracy:.4f}')