PYTHONPATH=/opt/rocm-6.4.1/share/amd_smi:$PYTHONPATH PYTORCH_ROCM_ARCH='gfx90a;gfx942' ROCM_HOME=/opt/rocm-6.4.1 FORCE_CUDA=1 pip install . --no-build-isolation
