# flow-matching

ENS deep learning project: conditional flow matching, optimal transport, and batch-size effects.

## Project Structure

- `src/`
  - `model.py` (should contain different classes of models we use and loss functions)
  - `training.py` (should contain different training methods we have for model training consisting flow matching)
  - `data_loader.py` (should return CIFAR (test/train) and MNIST (test/train) data in our desiered format)
  - `config.py` (should contain hyperparameters and global variable we use)
  - `plot.py` for drawing images, image grids, and CNF velocity fields
- `test/`
  - `cnf.py` different tests and logs for flow OT-matching
  - `vae.py` different tests and logs for VAE
  - `cnf_flow.py` runs the existing 2D CNF demo
  - ... some other architectures can be added...
- `experiments/`
  - `cnf-flow.png` is saved here by the 2D CNF demo
