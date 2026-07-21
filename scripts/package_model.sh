#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
build_dir="${project_dir}/build/sagemaker-model"
archive_path="${project_dir}/models/model.tar.gz"

rm -rf "${build_dir}"
mkdir -p "${build_dir}/code"
cp "${project_dir}/models/kmeans_artifact.json" "${build_dir}/"
cp "${project_dir}/src/inference.py" "${build_dir}/code/"
cp "${project_dir}/deployment/requirements.txt" "${build_dir}/code/"

tar -C "${build_dir}" -czf "${archive_path}" .
echo "Modelo SageMaker generado: ${archive_path}"
tar -tzf "${archive_path}"
