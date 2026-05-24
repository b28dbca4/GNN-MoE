"""
Download DG benchmark datasets.

Supports: PACS, VLCS, OfficeHome, TerraIncognita, DomainNet.

Strategy (in order of priority):
  1. Use DomainBed's built-in download script (most reliable)
  2. Use Hugging Face datasets hub
  3. Direct URL download (DomainNet only, from official source)
  4. Print manual download instructions as fallback

Usage:
    python scripts/download_data.py --data_dir ./data
    python scripts/download_data.py --data_dir ./data --dataset PACS
    python scripts/download_data.py --data_dir ./data --dataset PACS --method domainbed
    python scripts/download_data.py --data_dir ./data --dataset PACS --method huggingface
    python scripts/download_data.py --data_dir ./data --dataset PACS --method manual
"""

import os
import sys
import argparse
import subprocess
import shutil


# ============================================================
# Expected directory structure after download
# ============================================================
DATASET_STRUCTURE = {
    "PACS": {
        "subdir": "PACS",
        "domains": ["art_painting", "cartoon", "photo", "sketch"],
        "domainbed_name": "pacs",
    },
    "VLCS": {
        "subdir": "VLCS",
        "domains": ["VOC2007", "LabelMe", "Caltech101", "SUN09"],
        "domainbed_name": "vlcs",
    },
    "OfficeHome": {
        "subdir": "office_home",
        "domains": ["Art", "Clipart", "Product", "Real World"],
        "domainbed_name": "office_home",
    },
    "TerraIncognita": {
        "subdir": "terra_incognita",
        "domains": ["location_100", "location_38", "location_43", "location_46"],
        "domainbed_name": "terra_incognita",
    },
    "DomainNet": {
        "subdir": "domain_net",
        "domains": ["clipart", "infograph", "painting", "quickdraw", "real", "sketch"],
        "domainbed_name": "domain_net",
        "direct_urls": {
            "clipart": "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/clipart.zip",
            "infograph": "http://csr.bu.edu/ftp/visda/2019/multi-source/infograph.zip",
            "painting": "http://csr.bu.edu/ftp/visda/2019/multi-source/groundtruth/painting.zip",
            "quickdraw": "http://csr.bu.edu/ftp/visda/2019/multi-source/quickdraw.zip",
            "real": "http://csr.bu.edu/ftp/visda/2019/multi-source/real.zip",
            "sketch": "http://csr.bu.edu/ftp/visda/2019/multi-source/sketch.zip",
        },
    },
}

# Manual download links (fallback)
MANUAL_LINKS = {
    "PACS": [
        "Hugging Face: https://huggingface.co/datasets/Azeez577/PACS",
        "Kaggle: search 'PACS domain generalization' on kaggle.com",
        "DomainBed: git clone https://github.com/facebookresearch/DomainBed && python -m domainbed.scripts.download --data_dir ./data --dataset pacs",
        "Dassl: https://github.com/KaiyangZhou/Dassl.pytorch (auto-downloads PACS)",
    ],
    "VLCS": [
        "DomainBed: python -m domainbed.scripts.download --data_dir ./data --dataset vlcs",
        "G2DM: https://github.com/belaalb/G2DM#download-vlcs",
    ],
    "OfficeHome": [
        "Official: http://hemanthdv.org/OfficeHome-Dataset/",
        "DomainBed: python -m domainbed.scripts.download --data_dir ./data --dataset office_home",
    ],
    "TerraIncognita": [
        "DomainBed: python -m domainbed.scripts.download --data_dir ./data --dataset terra_incognita",
    ],
    "DomainNet": [
        "Official (~25GB): http://ai.bu.edu/M3SDA/ (download cleaned version)",
        "DomainBed: python -m domainbed.scripts.download --data_dir ./data --dataset domain_net",
    ],
}


def check_dataset_exists(data_dir, dataset_name):
    """Check if dataset directory already exists with expected structure."""
    info = DATASET_STRUCTURE[dataset_name]
    target_dir = os.path.join(data_dir, info["subdir"])

    if not os.path.isdir(target_dir):
        return False

    # Check at least one domain directory exists
    for domain in info["domains"]:
        domain_dir = os.path.join(target_dir, domain)
        if os.path.isdir(domain_dir):
            return True

    return False


# ============================================================
# Method 1: DomainBed script (most reliable)
# ============================================================
def download_via_domainbed(data_dir, dataset_name):
    """
    Use DomainBed's built-in download script.
    This is the most reliable method as DomainBed maintains updated URLs.
    """
    print(f"[{dataset_name}] Method: DomainBed download script")

    # Check if DomainBed is installed or available
    domainbed_name = DATASET_STRUCTURE[dataset_name]["domainbed_name"]

    # Try importing DomainBed
    try:
        import domainbed
        print("  DomainBed already installed.")
    except ImportError:
        print("  DomainBed not found. Installing from GitHub...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install",
             "git+https://github.com/facebookresearch/DomainBed.git"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            # If pip install fails, try cloning and running directly
            print("  pip install failed. Trying git clone method...")
            domainbed_dir = os.path.join(data_dir, "_domainbed_tmp")
            if not os.path.isdir(domainbed_dir):
                clone_result = subprocess.run(
                    ["git", "clone", "https://github.com/facebookresearch/DomainBed.git",
                     domainbed_dir],
                    capture_output=True, text=True
                )
                if clone_result.returncode != 0:
                    print(f"  ERROR: Cannot clone DomainBed: {clone_result.stderr}")
                    return False

            # Run the download script from cloned repo
            result = subprocess.run(
                [sys.executable, "-m", "domainbed.scripts.download",
                 f"--data_dir={data_dir}", f"--dataset={domainbed_name}"],
                cwd=domainbed_dir,
                capture_output=True, text=True
            )
            if result.returncode == 0:
                print(f"  Success! Downloaded via cloned DomainBed.")
                # Clean up temp clone
                shutil.rmtree(domainbed_dir, ignore_errors=True)
                return True
            else:
                print(f"  Clone method also failed: {result.stderr[:300]}")
                shutil.rmtree(domainbed_dir, ignore_errors=True)
                return False

    # If DomainBed is importable, run the download
    result = subprocess.run(
        [sys.executable, "-m", "domainbed.scripts.download",
         f"--data_dir={data_dir}", f"--dataset={domainbed_name}"],
        capture_output=True, text=True
    )

    if result.returncode == 0:
        print(f"  Success!")
        return True
    else:
        print(f"  Failed: {result.stderr[:300]}")
        return False


# ============================================================
# Method 2: Hugging Face datasets hub
# ============================================================
def download_via_huggingface(data_dir, dataset_name):
    """
    Download from Hugging Face datasets hub.
    Available for: PACS, OfficeHome (community uploads).
    """
    print(f"[{dataset_name}] Method: Hugging Face Hub")

    # Known HF dataset repos
    hf_repos = {
        "PACS": "Azeez577/PACS",
    }

    if dataset_name not in hf_repos:
        print(f"  No Hugging Face repo known for {dataset_name}.")
        return False

    repo_id = hf_repos[dataset_name]

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("  Installing huggingface_hub...")
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "huggingface_hub"],
            check=True, capture_output=True
        )
        from huggingface_hub import snapshot_download

    info = DATASET_STRUCTURE[dataset_name]
    target_dir = os.path.join(data_dir, info["subdir"])

    try:
        print(f"  Downloading from huggingface.co/datasets/{repo_id} ...")
        downloaded_path = snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=target_dir,
        )
        print(f"  Downloaded to {downloaded_path}")
        return True
    except Exception as e:
        print(f"  Failed: {e}")
        return False


# ============================================================
# Method 3: Direct URL (wget/curl)
# ============================================================
def download_via_direct(data_dir, dataset_name):
    """
    Download DomainNet directly from official URLs.
    Only works for DomainNet (other datasets use Google Drive which is unreliable).
    """
    print(f"[{dataset_name}] Method: Direct URL download")

    if dataset_name != "DomainNet":
        print(f"  Direct download only supported for DomainNet.")
        return False

    import zipfile

    info = DATASET_STRUCTURE[dataset_name]
    target_dir = os.path.join(data_dir, info["subdir"])
    os.makedirs(target_dir, exist_ok=True)

    for domain, url in info["direct_urls"].items():
        domain_dir = os.path.join(target_dir, domain)
        if os.path.isdir(domain_dir):
            print(f"  {domain}: already exists, skipping.")
            continue

        zip_path = os.path.join(data_dir, f"{domain}.zip")
        print(f"  Downloading {domain} from {url}...")

        # Try wget first, then curl
        success = False
        for downloader in [["wget", "-O", zip_path, url],
                           ["curl", "-L", "-o", zip_path, url]]:
            try:
                result = subprocess.run(downloader, capture_output=True, text=True, timeout=3600)
                if result.returncode == 0 and os.path.exists(zip_path):
                    success = True
                    break
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue

        if not success:
            print(f"  ERROR: Cannot download {domain}. Neither wget nor curl available.")
            return False

        # Extract
        print(f"  Extracting {domain}...")
        try:
            with zipfile.ZipFile(zip_path, 'r') as zf:
                zf.extractall(target_dir)
            os.remove(zip_path)
        except Exception as e:
            print(f"  Extract failed: {e}")
            return False

    print(f"  DomainNet downloaded to {target_dir}")
    return True


# ============================================================
# Method 4: Print manual instructions
# ============================================================
def print_manual_instructions(dataset_name):
    """Print manual download instructions as fallback."""
    print(f"\n{'='*60}")
    print(f"MANUAL DOWNLOAD INSTRUCTIONS: {dataset_name}")
    print(f"{'='*60}")

    links = MANUAL_LINKS.get(dataset_name, [])
    for i, link in enumerate(links, 1):
        print(f"  {i}. {link}")

    info = DATASET_STRUCTURE[dataset_name]
    print(f"\nExpected directory structure after download:")
    print(f"  {info['subdir']}/")
    for domain in info["domains"]:
        print(f"    {domain}/")
        print(f"      class_name/")
        print(f"        image1.jpg")
        print(f"        ...")

    print(f"\nEasiest method (recommended):")
    print(f"  1. Clone DomainBed:")
    print(f"     git clone https://github.com/facebookresearch/DomainBed.git")
    print(f"  2. Run download script:")
    print(f"     cd DomainBed")
    print(f"     python -m domainbed.scripts.download \\")
    print(f"       --data_dir=<YOUR_DATA_DIR> --dataset={info['domainbed_name']}")
    print(f"  3. Copy/symlink the dataset folder to your project's data dir")
    print(f"{'='*60}\n")


# ============================================================
# Main download orchestrator
# ============================================================
def download_dataset(data_dir, dataset_name, method="auto"):
    """
    Download a dataset using the specified method.

    Args:
        data_dir: where to save
        dataset_name: PACS, VLCS, OfficeHome, TerraIncognita, DomainNet
        method: auto | domainbed | huggingface | direct | manual
    """
    # Check if already downloaded
    if check_dataset_exists(data_dir, dataset_name):
        print(f"[{dataset_name}] Already exists at {data_dir}/{DATASET_STRUCTURE[dataset_name]['subdir']}, skipping.")
        return True

    os.makedirs(data_dir, exist_ok=True)

    if method == "manual":
        print_manual_instructions(dataset_name)
        return False

    if method == "auto":
        # Try methods in order: domainbed → huggingface → direct → manual
        methods = [
            ("DomainBed", download_via_domainbed),
            ("Hugging Face", download_via_huggingface),
            ("Direct URL", download_via_direct),
        ]

        for method_name, method_fn in methods:
            print(f"\n--- Trying {method_name}... ---")
            try:
                success = method_fn(data_dir, dataset_name)
                if success and check_dataset_exists(data_dir, dataset_name):
                    print(f"\n[{dataset_name}] Downloaded successfully via {method_name}!")
                    return True
            except Exception as e:
                print(f"  {method_name} failed with error: {e}")
                continue

        # All methods failed, print manual instructions
        print(f"\n[{dataset_name}] All automatic methods failed.")
        print_manual_instructions(dataset_name)
        return False

    elif method == "domainbed":
        return download_via_domainbed(data_dir, dataset_name)
    elif method == "huggingface":
        return download_via_huggingface(data_dir, dataset_name)
    elif method == "direct":
        return download_via_direct(data_dir, dataset_name)
    else:
        print(f"Unknown method: {method}")
        return False


def main():
    parser = argparse.ArgumentParser(
        description="Download DG benchmark datasets for GNN-MoE",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Methods:
  auto        Try DomainBed → HuggingFace → Direct URL → Manual (default)
  domainbed   Use DomainBed's script (git clones if needed)
  huggingface Download from HuggingFace Hub
  direct      Direct wget/curl (DomainNet only)
  manual      Just print download instructions

Examples:
  python scripts/download_data.py --data_dir ./data
  python scripts/download_data.py --data_dir ./data --dataset PACS
  python scripts/download_data.py --data_dir ./data --dataset PACS --method domainbed
  python scripts/download_data.py --data_dir ./data --method manual
        """
    )
    parser.add_argument("--data_dir", type=str, default="./data",
                        help="Directory to store datasets")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(DATASET_STRUCTURE.keys()),
                        help="Download a specific dataset (default: all except DomainNet)")
    parser.add_argument("--method", type=str, default="auto",
                        choices=["auto", "domainbed", "huggingface", "direct", "manual"],
                        help="Download method to use")
    args = parser.parse_args()

    print("=" * 60)
    print("GNN-MoE Dataset Downloader")
    print("=" * 60)

    if args.dataset:
        download_dataset(args.data_dir, args.dataset, args.method)
    else:
        # Download all (except DomainNet which is huge)
        datasets_to_download = ["PACS", "VLCS", "OfficeHome", "TerraIncognita"]
        for name in datasets_to_download:
            download_dataset(args.data_dir, name, args.method)
            print()

        print("\nNote: DomainNet (~25GB) not included by default. Download with:")
        print(f"  python scripts/download_data.py --data_dir {args.data_dir} --dataset DomainNet")

    # Final verification
    print(f"\n{'='*60}")
    print("Dataset Status:")
    print(f"{'='*60}")
    for name, info in DATASET_STRUCTURE.items():
        exists = check_dataset_exists(args.data_dir, name)
        status = "OK" if exists else "MISSING"
        icon = "+" if exists else "-"
        print(f"  [{icon}] {name:<18} {status}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()