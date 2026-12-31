import os
import shutil
from pathlib import Path

import boto3
from botocore.exceptions import ClientError

from backend.config import get_settings

settings = get_settings()

S3_BUCKET_NAME = settings.s3_bucket_name

def _local_path(storage_key):
    root = (Path(__file__).resolve().parents[1] / "data" / "northstar_full_local" / "documents").resolve()
    target = (root / storage_key).resolve()
    if not target.is_relative_to(root) or target == root:
        raise ValueError("Invalid storage key.")
    return target



def get_s3_client():
    """
    Create an S3 client using the standard AWS
    credential provider chain.

    Supports local AWS SSO profiles, environment
    credentials and deployment IAM roles.
    """

    return boto3.client(
        "s3",
        region_name=settings.aws_region,
    )


def upload_file(
    file_path: Path,
    storage_key: str,
    content_type: str | None = None,
) -> None:
    """
    Upload a local file to the Northstar S3 bucket.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if os.getenv("NORTHSTAR_FULL_LOCAL") == "1":
        target = _local_path(storage_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(file_path, target)
        return

    extra_args = {}

    if content_type:
        extra_args["ContentType"] = content_type

    get_s3_client().upload_file(
        str(file_path),
        S3_BUCKET_NAME,
        storage_key,
        ExtraArgs=extra_args or None,
    )


def download_file(
    storage_key: str,
    file_path: Path,
) -> None:
    """
    Download a file from the Northstar S3 bucket.
    """

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    if os.getenv("NORTHSTAR_FULL_LOCAL") == "1":
        shutil.copyfile(_local_path(storage_key), file_path)
        return

    get_s3_client().download_file(
        S3_BUCKET_NAME,
        storage_key,
        str(file_path),
    )


def delete_file(storage_key: str) -> None:
    """
    Delete an object from the Northstar S3 bucket.
    """

    if os.getenv("NORTHSTAR_FULL_LOCAL") == "1":
        _local_path(storage_key).unlink(missing_ok=True)
        return

    get_s3_client().delete_object(
        Bucket=S3_BUCKET_NAME,
        Key=storage_key,
    )


def file_exists(storage_key: str) -> bool:
    """
    Check whether an object exists in the Northstar S3 bucket.
    """

    if os.getenv("NORTHSTAR_FULL_LOCAL") == "1":
        return _local_path(storage_key).is_file()

    try:
        get_s3_client().head_object(
            Bucket=S3_BUCKET_NAME,
            Key=storage_key,
        )
        return True
    except ClientError:
        return False
