#!/usr/bin/env Rscript
# Execute the pinned, unmodified authors' gibbs_glasso function. Namespace
# substitutions in deterministic mode affect this R process only and expose
# the conditional algebra with the same supplied random variates as Python.
args=commandArgs(TRUE)
mode=args[1]
root=normalizePath('outputs/ltn_source_reproduction_20261110')
source(file.path(root,'upstream/LTN/R/gibbs_glasso.R'))
fixture=file.path(root,'source_check')
Y=t(as.matrix(read.csv(file.path(fixture,'Y.csv'),header=FALSE)))
YL=t(as.matrix(read.csv(file.path(fixture,'YL.csv'),header=FALSE)))
if(mode=='deterministic'){
  omega0=as.matrix(read.csv(file.path(fixture,'Omega0.csv'),header=FALSE))
  capture=list()
  assignInNamespace('rWishart',function(n,df,Sigma)array(omega0,c(nrow(omega0),ncol(omega0),1)),ns='stats')
  assignInNamespace('rgamma',function(n,shape,rate=1,scale=1/rate)rep(1,n),ns='stats')
  assignInNamespace('rinvgauss',function(n,...)rep(.7,n),ns='statmod')
  assignInNamespace('rpg',function(num,h,z)rep(.2,num),ns='BayesLogit')
  assignInNamespace('rmvnorm',function(n,mean,sigma,...){
    capture[[length(capture)+1]] <<- list(mean=as.vector(mean),covariance=sigma)
    matrix(as.vector(mean),nrow=n,byrow=TRUE)
  },ns='mvtnorm')
  fit=gibbs_glasso(niter=2,YL=YL,Y=Y,SEED=1,lambda=10)
  jsonlite::write_json(list(mu=as.vector(fit$MU[,2]),Omega=fit$OMEGA[[2]],conditionals=capture),
    file.path(fixture,'r_deterministic.json'),auto_unbox=TRUE,digits=17)
  cat('Deterministic source sweep completed; all supplied random variates fixed.\n')
}else if(mode=='mixed'){
  source(file.path(root,'upstream/LTN_analysis1/src/LTN/mixed_effects.R'))
  p=nrow(Y);N=ncol(Y);g=5;q1=1;q2=3
  Xadjust=as.matrix(read.csv(file.path(fixture,'mixed_X.csv'),header=FALSE))
  psi=t(as.matrix(read.csv(file.path(fixture,'mixed_psi.csv'),header=FALSE)))
  phi_eps=scan(file.path(fixture,'mixed_phi.csv'),quiet=TRUE)
  grouplabel=as.integer(scan(file.path(fixture,'mixed_groups.csv'),quiet=TRUE))+1
  nl=as.numeric(table(grouplabel));omega2=as.matrix(read.csv(file.path(fixture,'Omega0.csv'),header=FALSE))
  Xtest=matrix(rep(c(0,1),length.out=N),ncol=1);X=cbind(Xtest,Xadjust)
  beta=matrix(0,4,p);beta1=matrix(0,1,p);z=matrix(0,2,N);alpha=matrix(0,2,p)
  gprior_m=100
  assignInNamespace('rmvnorm',function(n,mean,sigma,...)matrix(rep(as.vector(mean),n),nrow=n,byrow=TRUE),ns='mvtnorm')
  # Evaluate actual parsed assignments from the authors' function, rather
  # than transcribing the formulas into a second reference implementation.
  expressions=as.list(body(gibbs_crossgroup))[-1]
  loop=Filter(function(x)is.call(x)&&identical(x[[1]],as.name('for'))&&identical(x[[2]],as.name('it')),expressions)[[1]]
  steps=as.list(loop[[4]])[-1]
  subject=Filter(function(x)is.call(x)&&identical(x[[1]],as.name('if'))&&identical(x[[2]],as.name('reff')),steps)[[1]]
  subject_steps=as.list(subject[[3]])[-1]
  assignment=function(x,names)is.call(x)&&as.character(x[[1]])%in%c('=','<-')&&is.symbol(x[[2]])&&as.character(x[[2]])%in%names
  for(step in subject_steps)if(assignment(step,c('Clist','diff','groupdiff','gamlist','gam')))eval(step)
  # Only the coefficient block: the loop assigns `m` earlier too (the psi update).
  first=which(vapply(steps,function(x)assignment(x,'invXTX'),logical(1)))[1]
  for(step in steps[first:length(steps)])if(assignment(step,c('invXTX','m_common','m','beta2')))eval(step)
  jsonlite::write_json(list(gamma=t(gam),B=beta2,row_covariance=invXTX),
    file.path(fixture,'r_mixed_conditionals.json'),auto_unbox=TRUE,digits=17)
  cat('Extracted original mixed-model Gaussian blocks completed\n')
}else{
  chain=as.integer(args[2]); niter=as.integer(args[3]); seed=c(11,22)[chain+1]
  start=proc.time()[3]
  fit=gibbs_glasso(niter=niter,YL=YL,Y=Y,SEED=seed,lambda=10)
  keep=seq(niter/2+1,niter,by=3)
  jsonlite::write_json(list(mu=t(fit$MU[,keep]),Omega=fit$OMEGA[keep],lam=fit$LAM[keep],
      seed=seed,iters=niter,seconds=unname(proc.time()[3]-start)),
      file.path(fixture,paste0('r_chain',chain,'.json')),digits=17,auto_unbox=TRUE)
  cat('Original R chain',chain,'completed in',proc.time()[3]-start,'seconds\n')
}
