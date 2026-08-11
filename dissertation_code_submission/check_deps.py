import sys

required = [
    'torch',
    'torchvision',
    'torchaudio',
    'numpy',
    'pandas',
    'scipy',
    'sklearn',
    'matplotlib',
    'yaml',
    'tqdm',
    'mne'
]

missing = []
for pkg in required:
    try:
        __import__(pkg)
        print(f"✅ {pkg.ljust(15)} Installed")
    except ImportError:
        print(f"❌ {pkg.ljust(15)} MISSING")
        missing.append(pkg)

if missing:
    print(f"\nMissing packages: {' '.join(missing)}")
    sys.exit(1)
else:
    print("\n🎉 ALL DEPENDENCIES SUCCESSFULLY LOADED!")
    sys.exit(0)
