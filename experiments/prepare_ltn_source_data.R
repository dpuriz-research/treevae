#!/usr/bin/env Rscript
# Preserve the authors' tax_tree/seqtab2y functions and top-OTU selection.
# Replace phyloseq storage wrappers with ordinary matrices; no model changes.
root=normalizePath('outputs/ltn_source_reproduction_20261110')
repo=file.path(root,'upstream/LTN_analysis1')
out=file.path(root,'diabimmune');dir.create(out,showWarnings=FALSE)
library(ape);library(data.tree)
source(file.path(repo,'src/LTN/utils.R'))
raw=read.csv(file.path(repo,'res/diabimmune_t1d_16s_otu_table.txt'),sep='\t',row.names=1)
counts=apply(as.matrix(raw[,-ncol(raw)]),1:2,as.numeric)
dimnames(counts)=list(rownames(raw),colnames(raw)[-ncol(raw)])
taxonomy=do.call(rbind,sapply(as.character(raw[,ncol(raw)]),function(x)strsplit(x,';  ')))
rownames(taxonomy)=rownames(counts)
colnames(taxonomy)=c('Kingdom','Phylum','Class','Order','Family','Genus','Species')
load(file.path(repo,'res/diabimmune_t1d_16s_metadata.rdata'))
rownames(md_16S)=as.character(md_16S$G_id)
meta=md_16S[colnames(counts),]
stopifnot(!anyNA(meta$G_id),nrow(counts)==2240,ncol(counts)==777)
write.csv(meta,file.path(out,'metadata.csv'),row.names=FALSE)
fulltree=file.path(out,'full_taxonomy_tree.rds')
if(file.exists(fulltree)){
 tree=readRDS(fulltree)
}else{
 cat('Starting unchanged authors tax_tree on all 2240 OTUs\n');flush.console()
 started=proc.time()[3];tree=tax_tree(taxonomy);saveRDS(tree,fulltree)
 cat('Full taxonomy tree seconds:',proc.time()[3]-started,'\n');flush.console()
}
relative=t(t(counts)/colSums(counts))
top=names(sort(rowSums(relative),decreasing=TRUE)[1:100])
tree=ape::keep.tip(tree,top)
tree$node.label=as.character(101:199)
node=data.tree::as.Node(tree)
taxa=node$Get('name',traversal='pre-order',filterFun=data.tree::isLeaf)
counts=t(counts[taxa,,drop=FALSE])
internal=node$Get('name',traversal='pre-order',filterFun=data.tree::isNotLeaf)
masks=function(node){
 descendants=function(x)x$Get('name',filterFun=data.tree::isLeaf,traversal='pre-order')
 parent=as.numeric(taxa %in% descendants(node))
 left=as.numeric(taxa %in% descendants(node$children[[1]]))
 list(parent=parent,left=left)
}
parts=node$Get(masks,traversal='pre-order',filterFun=data.tree::isNotLeaf,simplify=FALSE)
parent=do.call(rbind,lapply(parts,function(x)x$parent))
left=do.call(rbind,lapply(parts,function(x)x$left))
# Cross-check against the authors' count-to-node conversion on several rows.
check=seqtab2y(counts[1:3,,drop=FALSE],tree)
stopifnot(max(abs(check$Y-counts[1:3,,drop=FALSE]%*%t(parent)))==0)
stopifnot(max(abs(check$YL-counts[1:3,,drop=FALSE]%*%t(left)))==0)
write.table(counts,file.path(out,'counts.csv'),sep=',',row.names=FALSE,col.names=FALSE)
write.table(parent,file.path(out,'parent_mask.csv'),sep=',',row.names=FALSE,col.names=FALSE)
write.table(left,file.path(out,'left_mask.csv'),sep=',',row.names=FALSE,col.names=FALSE)
writeLines(taxa,file.path(out,'taxa.txt'));writeLines(rownames(counts),file.path(out,'samples.txt'))
ape::write.tree(tree,file=file.path(out,'tree.nwk'))
saveRDS(list(counts=counts,tree=tree,left=left,parent=parent,metadata=meta),file.path(out,'data.rds'))
jsonlite::write_json(list(N=nrow(counts),K=ncol(counts),subjects=length(unique(meta$Subject_ID)),
 total_zeros=mean(counts==0),depth_range=range(rowSums(counts)),
 method='Original full taxonomy tree and top-100 sum-of-relative-abundances selection; matrix storage replaces phyloseq wrappers',
 node_count_conversion_checked=TRUE),file.path(out,'provenance.json'),auto_unbox=TRUE,digits=17)
cat('Prepared source DIABIMMUNE data:',nrow(counts),'rows,',ncol(counts),'taxa\n')
