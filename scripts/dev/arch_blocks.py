"""Print which archs engage each optimized block (generated from the arch manifests) and the outliers."""

from yunshu_engine.arch import manifest, registry

if __name__ == "__main__":
    print(manifest.report(registry.all_blocks()))
