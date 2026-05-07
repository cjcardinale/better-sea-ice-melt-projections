"""
Upload a local NetCDF file to an S3 bucket, either as a raw .nc file or as a zarr store, either as a raw .nc file or as a zarr store.

Usage:
    python upload_nc_to_s3.py <local_file> <s3_path> [--profile PROFILE] [--zarr] [--zarr]

Examples:
    # Upload as NetCDFs:
    # Upload as NetCDF
    python upload_nc_to_s3.py files/data.nc s3://my-bucket/path/data.nc

    # Convert and upload as zarr store (with consolidated metadata)

    # Convert and upload as zarr store (with consolidated metadata)
    python upload_nc_to_s3.py files/MRI-ESM2-0_sifbMRI-ESM2-0_sifb.nc s3://my-bucket/path/MRI-ESM2-0_sifb.zarrMRI-ESM2-0_sifb.zarr --zarrzarr

Requires active AWS credentials. On CryoCloud, run ./get_aws_temp_creds.sh first
to write temporary credentials to the 'temp-session' profile.
"""

import argparse
import os
import sys
import s3fs
import xarray as xr
from zarr import consolidate_metadata
import xarray as xr
from zarr import consolidate_metadata


def upload_nc_to_s3(local_file: str, s3_path: str, profile: str = "temp-session") -> None:
    if not os.path.isfile(local_file):
        sys.exit(f"Error: local file not found: {local_file}")

    if not s3_path.startswith("s3://"):
        sys.exit(f"Error: s3_path must start with s3://, got: {s3_path}")

    file_size_mb = os.path.getsize(local_file) / 1e6
    print(f"Uploading {local_file} ({file_size_mb:.1f} MB) -> {s3_path}")

    s3 = s3fs.S3FileSystem(profile=profile)
    s3.put(local_file, s3_path)

    print("Upload complete.")


def upload_nc_to_zarr_s3(local_file: str, s3_path: str, profile: stupload_nc_to_zarr_s3(local_file: str, s3_path: str, profile: str = "temp-session") -> None:
    if not os.path.isfile(local_file):
        sys.exit(f"Error: local file not found: {local_file}")

    if not s3_path.startswith("s3://"):
        sys.exit(f"Error: s3_path must start with s3://, "temp-session") -> None:
    if not os.path.isfile(local_file):
        sys.exit(f"Error: local file not found: {local_file}")

    if not s3_path.startswith("s3://"):
        sys.exit(f"Error: s3_path must start with s3://, got: {s3_path}")

    print(f"Opening {local_file}")
    ds = xr.open_dataset(local_file)

    s3 = s3fs.S3FileSystem(profile=profile)
    store = s3fs.S3Map(root=s3_path, s3=s3)

    print(f"Writing zarr store -> {s3_path}")
    ds.to_zarr(store=store, mode="w")

    print("Consolidating metadata...")
    consolidate_metadata(store)

    print("Done.")


def main():
    parser = argot: {s3_path}")

    print(f"Opening {local_file}")
    ds = xr.open_dataset(local_file)

    s3 = s3fs.S3FileSystem(profile=profile)
    store = s3fs.S3Map(root=s3_path, s3=s3)

    print(f"Writing zarr store -> {s3_path}")
    ds.to_zarr(store=store, mode="w")

    print("Consolidating metadata...")
    consolidate_metadata(store)

    print("Done.")


def main():
    parser = argparse.ArgumentParser(
        
        description="Upload a NetCDF file to S3 as .nc or as a zarr store."
     as .nc or as a zarr store."
    )
    parser.add_argument("local_file", help="Path to the local .nc file")
    parser.add_argument("s3_path", help="Destination S3 path (e.g. s3://bucket/path/file.nc or .zarr or .zarr)")
    parser.add_argument(
        "--profile",
        default="temp-session",
        help="AWS credentials profile to use (default: temp-session)",
    )
    parser.add_parser.add_argument(
        "--zarr",
        actionument(
        "--zarr",
        action="store_true",
        help="Write as a zarr store instead of uploadin"store_true",
        help="Write as a zarr store instead of uploading the raw .nc file",
    )
    args = parser.parse_args()

    if args.zarr:
        upload_nc_to_zarr_s3(args.local_file, args.s3_path, args.profile)
    else:
     the raw .nc file",
    )
    args = parser.parse_args()

    if args.zarr:
        upload_nc_to_zarr_s3(args.local_file, args.s3_path, args.profile)
    else:
        upload_nc_to_s3(args.local_file, args.s3_path, args.profile)


if __name__ == "__main__":
    main()
