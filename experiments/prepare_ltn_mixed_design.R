#!/usr/bin/env Rscript
root=normalizePath('outputs/ltn_source_reproduction_20261110')
out=file.path(root,'diabimmune')
meta=read.csv(file.path(out,'metadata.csv'),check.names=FALSE)
rownames(meta)=as.character(meta$G_id)
subject=data.frame(readxl::read_excel(file.path(root,'upstream/LTN_analysis1/res/mmc2.xlsx')))
rownames(subject)=subject$ID..E.Espoo..Finland..T.Tartu..Estonia
meta$sero_age=subject[as.character(meta$Subject_ID),'Age.at.sero.conversion..yrs']*365
meta$sero_age[is.na(meta$sero_age)]=max(meta$Age_at_Collection)+1
meta$post_seroconversion=meta$Age_at_Collection>meta$sero_age
diet=c('BF','Solid_Food','Eggs','Fish','Soy_Prod','Rye','Barley','Buckwheat_Millet')
formula=as.formula(paste('~Case_Control+log(Age_at_Collection)+Country+post_seroconversion+Gender+',paste(diet,collapse='+')))
design=model.matrix(formula,data=meta)
stopifnot(all(is.finite(design)),qr(design)$rank==ncol(design))
meta=meta[rownames(design),,drop=FALSE]
write.table(design,file.path(out,'design.csv'),sep=',',row.names=FALSE,col.names=FALSE)
writeLines(colnames(design),file.path(out,'design_columns.txt'))
writeLines(rownames(design),file.path(out,'design_samples.txt'))
groups=as.integer(factor(meta$Subject_ID))-1
write.table(groups,file.path(out,'groups.csv'),sep=',',row.names=FALSE,col.names=FALSE)
write.csv(meta,file.path(out,'design_metadata.csv'),row.names=FALSE)
jsonlite::write_json(list(N=nrow(design),q=ncol(design),subjects=length(unique(groups)),
 formula=deparse(formula),missing_covariate_rows_omitted=777-nrow(design),matrix_normal_prior_g=100),
 file.path(out,'design_provenance.json'),auto_unbox=TRUE,digits=17)
cat('Prepared mixed design',nrow(design),'x',ncol(design),'with',length(unique(groups)),'subjects\n')
