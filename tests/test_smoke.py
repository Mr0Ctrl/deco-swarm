import jax

def test_jax_gpu():
    assert jax.default_backend() == "gpu"

def test_package_imports():
    import src
    assert isinstance(src.__version__, str)

def test_jax_devices():
    assert len(jax.devices()) >= 1