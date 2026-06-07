下面这些是**可以直接 `wget` 的具体下载链接**，适合测试复杂图，包括 Circos、chord/link plot、multi-track genome plot、single-cell multi-panel figure。

## 1. TCGA / cBioPortal：最适合做 cancer circos

cBioPortal 文档说明每个 study 可以从 DataHub 下载完整数据包。TCGA PanCancer Atlas 数据一般包含 clinical、mutation、CNA、mRNA、sample annotation 等，适合做多轨道 Circos。([cBioPortal 文档][1])

```bash
# Breast cancer: BRCA
wget -c https://cbioportal-datahub.s3.amazonaws.com/brca_tcga_pan_can_atlas_2018.tar.gz

# Glioblastoma: GBM
wget -c https://cbioportal-datahub.s3.amazonaws.com/gbm_tcga_pan_can_atlas_2018.tar.gz

# Lung adenocarcinoma: LUAD
wget -c https://cbioportal-datahub.s3.amazonaws.com/luad_tcga_pan_can_atlas_2018.tar.gz

# Colorectal cancer: COADREAD
wget -c https://cbioportal-datahub.s3.amazonaws.com/coadread_tcga_pan_can_atlas_2018.tar.gz
```

推荐先用：

```bash
wget -c https://cbioportal-datahub.s3.amazonaws.com/brca_tcga_pan_can_atlas_2018.tar.gz
```

BRCA 最适合让 agent 画：

```text
mutation density + CNA gain/loss + expression heatmap track + clinical subtype annotation + driver gene label circos
```

---

## 2. 10x Genomics PBMC Multiome：适合复杂 single-cell 多面板图

这是 10x PBMC Multiome 数据，RNA + ATAC 同细胞数据。Signac 官方 vignette 直接给了这些 `wget` 链接。([stuartlab.org][2])

```bash
# RNA + ATAC feature-barcode matrix
wget -c https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_filtered_feature_bc_matrix.h5

# ATAC fragments
wget -c https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_atac_fragments.tsv.gz

# Tabix index
wget -c https://cf.10xgenomics.com/samples/cell-arc/1.0.0/pbmc_granulocyte_sorted_10k/pbmc_granulocyte_sorted_10k_atac_fragments.tsv.gz.tbi

# PBMC reference annotation object
wget -c https://zenodo.org/records/7779017/files/pbmc_multimodal_2023.rds?download=1 -O pbmc_multimodal_2023.rds
```

适合测试 agent：

```text
UMAP + cell type annotation + marker dot plot + ATAC accessibility heatmap + RNA-ATAC peak-gene link plot
```

---

## 3. 4DN / Hi-C：最像 Circos link 的复杂数据

4DN 的 `.mcool` / `.hic` 是 Hi-C contact matrix，可以画染色体间 / 染色体内 interaction links。4DN FAQ 说明 `.hic` 可用于 Juicebox，`.mcool` 可用于 HiGlass，`.mcool` 是 HDF5-based cooler 格式。([4DN数据门户][3])

### GM12878 Hi-C `.mcool`

```bash
wget -c https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/d6abea45-b0bb-4154-9854-1d3075b98097/4DNFIXP4QG5B.mcool
```

这个链接来自 4DN Portal 相关教程示例。([GitHub][4])

### Control Hi-C `.hic`

```bash
wget -c https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/7386f953-8da9-47b0-acb2-931cba810544/4DNFIOTPSS3L.hic
```

### Heat-shock Hi-C `.mcool`

```bash
wget -c https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/4f1479a2-4226-4163-ba99-837f2c8f4ac0/4DNFI8DRD739.mcool
```

这两个链接来自 HicAggR / Bioconductor 示例。([bioconductor.posit.co][5])

适合测试 agent：

```text
chromosome ideogram + inter-chromosomal Hi-C links + intra-chromosomal arc links + contact density outer track
```

---

## 4. UCSC hg38 注释：Circos 必备辅助数据

画 Circos 一般还需要染色体长度、cytoband、基因坐标。直接下这些：

```bash
# hg38 chromosome sizes
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes

# hg38 cytoband
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cytoBand.txt.gz

# hg38 refGene annotation
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz
```

---

## 我建议你第一轮就用这一组

```bash
mkdir -p agent_complex_plot_test
cd agent_complex_plot_test

# TCGA BRCA multi-omics
wget -c https://cbioportal-datahub.s3.amazonaws.com/brca_tcga_pan_can_atlas_2018.tar.gz

# Circos genome annotation
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.chrom.sizes
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/cytoBand.txt.gz
wget -c https://hgdownload.soe.ucsc.edu/goldenPath/hg38/database/refGene.txt.gz

# Hi-C interaction data for link-heavy circos
wget -c https://4dn-open-data-public.s3.amazonaws.com/fourfront-webprod/wfoutput/d6abea45-b0bb-4154-9854-1d3075b98097/4DNFIXP4QG5B.mcool
```

这组最适合测 agent 是否能画出真正复杂的图：**TCGA 负责多组学 track，UCSC 负责 genome coordinate annotation，4DN 负责 circos link / interaction arcs**。

[1]: https://docs.cbioportal.org/downloads/?utm_source=chatgpt.com "Downloads"
[2]: https://stuartlab.org/signac/articles/pbmc_multiomic "Joint RNA and ATAC analysis: 10x multiomic • Signac"
[3]: https://data.4dnucleome.org/help/user-guide/faq?utm_source=chatgpt.com "FAQ - 4DN Data Portal - 4D Nucleome"
[4]: https://github.com/WangJiuming/YOLOOP?utm_source=chatgpt.com "WangJiuming/YOLOOP"
[5]: https://bioconductor.posit.co/packages/3.23/bioc/vignettes/HicAggR/inst/doc/HicAggR.html?utm_source=chatgpt.com "HicAggR - In depth tutorial"
