## install

### linux / macos (reap)

```sh
reap install --bundle github.com/khimaros/hierophant
```

### manual

download the archive for your platform from the assets below, verify checksums, and extract:

```sh
sha256sum -c SHA256SUMS --ignore-missing
tar -xzf hierophant-<version>-<target>.tar.gz
```

## quick start

```sh
hierophant --version
hierophant core info --hf-repo unsloth/Qwen3.5-0.8B-MTP-GGUF:Q8_0
hierophant build unsloth/Qwen3.5-0.8B-MTP-GGUF:Q8_0
```
