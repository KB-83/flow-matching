# flow-matching
ENS deep learning project: conditional flow matching, optimal transport, and batch-size effects.

# Project Structure :

 src folder-
    *model.py (should contain different classes of models we use and loss functions)
    *training.py (should contain different training methods we have for model training consisting flow matching)
    *data.loader.py (should return CIFAR (test/train) and MNIST (test/train) data in our desiered format)
    *config.py (should contain hyperparameters and global variable we use)

test folder-
    *cnf.py  different tests and logs for flow OT-matching
    *vae.py  different tests and logs for VAE
    ... some other architectures can be added...

experiments folder-
    *outputs of tests should be saved here