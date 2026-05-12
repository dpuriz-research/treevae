import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributions as dist
import pandas as pd
import numpy as np
from torch.utils.data import DataLoader, Dataset
import json
import os
from typing import List, Optional, Dict

class ZINB_VAE(nn.Module):
    """
    Zero-Inflated Negative Binomial VAE for microbiome count data
    
    Model: x|z ~ ZINB(μ, θ, π) where:
    - μ (mean): depends on z
    - θ (dispersion): learned per species
    - π (zero-inflation): depends on z
    """
    def __init__(self, 
                 n_species: int,
                 n_metadata: int,
                 latent_dim: int = 32,
                 hidden_dims: list = [128, 64]):
        super().__init__()
        
        self.n_species = n_species
        self.n_metadata = n_metadata
        self.latent_dim = latent_dim
        self.input_dim = n_species + n_metadata
        
        # === ENCODER q(z|x) ===
        encoder_layers = []
        prev_dim = self.input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = h_dim
        
        self.encoder = nn.Sequential(*encoder_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # === DECODER p(x|z) ===
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = h_dim
        
        self.decoder = nn.Sequential(*decoder_layers)
        
        # ZINB parameters for species (conditional on z)
        self.mean_decoder = nn.Linear(prev_dim, n_species)  # log(μ)
        self.zi_decoder = nn.Linear(prev_dim, n_species)    # logit(π)
        
        # Dispersion parameter θ (one per species, learned globally)
        self.theta = nn.Parameter(torch.randn(n_species))
        
        # Decoder for metadata (simple Gaussian)
        if n_metadata > 0:
            self.metadata_decoder = nn.Linear(prev_dim, n_metadata)
    
    def encode(self, x):
        """
        Encode input to latent distribution parameters
        
        Args:
            x: [batch, n_species + n_metadata]
        Returns:
            mu, logvar: [batch, latent_dim]
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """
        Decode latent z to ZINB parameters
        
        Args:
            z: [batch, latent_dim]
        Returns:
            dict with ZINB parameters and metadata reconstruction
        """
        h = self.decoder(z)
        
        # ZINB parameters
        log_mu = self.mean_decoder(h)  # [batch, n_species]
        mu_recon = torch.exp(log_mu)   # Ensure positive mean
        
        zi_logits = self.zi_decoder(h)  # [batch, n_species]
        
        # Dispersion (ensure positive)
        theta = torch.exp(self.theta)  # [n_species]
        
        # FIX: key is 'mu_recon' (not 'mu') to avoid collision with encoder's 'mu' in forward()
        outputs = {
            'mu_recon': mu_recon,
            'theta': theta,
            'zi_logits': zi_logits
        }
        
        # Metadata reconstruction
        if self.n_metadata > 0:
            metadata_recon = self.metadata_decoder(h)
            outputs['metadata_recon'] = metadata_recon
        
        return outputs
    
    def forward(self, x):
        """Full forward pass"""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        
        # FIX: set encoder outputs explicitly AFTER **recon so they are never overwritten.
        # (Previously **recon came last and its 'mu' key silently clobbered the encoder mu.)
        return {
            'z': z,
            **recon,        # mu_recon, theta, zi_logits, [metadata_recon]
            'mu': mu,       # encoder mu    [batch, latent_dim]
            'logvar': logvar,  # encoder logvar [batch, latent_dim]
        }
    
    def zinb_log_prob(self, x, mu, theta, zi_logits):
        """
        Zero-Inflated Negative Binomial log probability
        
        ZINB(x; μ, θ, π) = π * I(x=0) + (1-π) * NB(x; μ, θ)
        
        Args:
            x: observed counts [batch, n_species]
            mu: mean [batch, n_species]
            theta: dispersion [n_species]
            zi_logits: zero-inflation logits [batch, n_species]
        """
        eps = 1e-15
        
        # Zero-inflation probability
        zi_probs = torch.sigmoid(zi_logits)  # π
        
        # Negative Binomial log probability
        theta = theta.unsqueeze(0)  # [1, n_species]
        
        nb_log_prob = (
            torch.lgamma(x + theta + eps) 
            - torch.lgamma(theta + eps) 
            - torch.lgamma(x + 1.0)
            + theta * torch.log(theta + eps)
            + x * torch.log(mu + eps)
            - (x + theta) * torch.log(mu + theta + eps)
        )
        
        # ZINB log probability
        zero_case = torch.log(zi_probs + (1 - zi_probs) * torch.exp(nb_log_prob) + eps)
        non_zero_case = torch.log(1 - zi_probs + eps) + nb_log_prob
        
        zinb_log_prob = torch.where(x < 1e-8, zero_case, non_zero_case)
        
        return zinb_log_prob
    
    def loss_function(self, x_counts, x_metadata, outputs, beta=1.0):
        """
        ELBO loss = E[log p(x|z)] - β * KL(q(z|x) || p(z))
        """
        # FIX: use mu_recon [batch, n_species] for reconstruction
        #      use mu/logvar [batch, latent_dim] for KL
        mu     = outputs['mu']       # encoder mean     [batch, latent_dim]
        logvar = outputs['logvar']   # encoder log-var  [batch, latent_dim]
        recon_mu   = outputs['mu_recon']  # ZINB mean   [batch, n_species]
        theta      = outputs['theta']
        zi_logits  = outputs['zi_logits']
        
        # Reconstruction loss
        zinb_ll = self.zinb_log_prob(x_counts, recon_mu, theta, zi_logits)
        recon_loss_counts = -zinb_ll.sum(dim=1).mean()
        
        if self.n_metadata > 0:
            metadata_recon = outputs['metadata_recon']
            recon_loss_metadata = F.mse_loss(metadata_recon, x_metadata, reduction='mean')
        else:
            recon_loss_metadata = torch.tensor(0.0, device=x_counts.device)
        
        # KL divergence — now correctly uses latent_dim-shaped tensors
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        
        total_loss = recon_loss_counts + recon_loss_metadata + beta * kl_loss
        
        return {
            'loss': total_loss,
            'recon_counts': recon_loss_counts,
            'recon_metadata': recon_loss_metadata,
            'kl_loss': kl_loss
        }
    
    def sample(self, n_samples, device='cpu'):
        """Generate synthetic samples from the prior p(z)"""
        with torch.no_grad():
            z = torch.randn(n_samples, self.latent_dim).to(device)
            outputs = self.decode(z)
            
            mu = outputs['mu_recon']  # FIX: updated key
            theta = outputs['theta']
            zi_logits = outputs['zi_logits']
            zi_probs = torch.sigmoid(zi_logits)
            
            # Sample from ZINB
            is_zero = torch.bernoulli(zi_probs)
            
            theta_expanded = theta.unsqueeze(0).expand(n_samples, -1)
            concentration = theta_expanded
            rate = theta_expanded / (mu + 1e-8)
            
            gamma_samples = torch.distributions.Gamma(concentration, rate).sample()
            nb_samples = torch.distributions.Poisson(gamma_samples).sample()
            
            counts = nb_samples * (1 - is_zero)
            
            if self.n_metadata > 0:
                metadata = outputs['metadata_recon']
            else:
                metadata = None
            
            return counts, metadata


class MicrobiomeCountDataset(Dataset):
    """Dataset for microbiome count data with flexible predictor selection"""
    def __init__(self, 
                 counts_csv: str,
                 metadata_csv: str,
                 species_subset: Optional[List[str]] = None,
                 n_species: Optional[int] = 50,
                 species_selection: str = 'prevalence',
                 metadata_subset: Optional[List[str]] = None,
                 use_metadata: bool = True):
        """
        Args:
            counts_csv: Path to counts CSV
            metadata_csv: Path to metadata CSV
            species_subset: List of specific species names to use (overrides n_species)
            n_species: Number of top species to select (used if species_subset is None)
            species_selection: How to select species ('prevalence', 'variance', 'mean')
            metadata_subset: List of specific metadata columns to use
            use_metadata: Whether to include metadata at all
        """
        # Load data
        self.counts = pd.read_csv(counts_csv, index_col=0)
        self.metadata = pd.read_csv(metadata_csv, index_col=0)
        
        # Align samples
        common_samples = self.counts.index.intersection(self.metadata.index)
        self.counts = self.counts.loc[common_samples]
        self.metadata = self.metadata.loc[common_samples]
        
        # === SPECIES SELECTION ===
        if species_subset is not None:
            available_species = [s for s in species_subset if s in self.counts.columns]
            if len(available_species) < len(species_subset):
                missing = set(species_subset) - set(available_species)
                print(f"Warning: {len(missing)} species not found: {list(missing)[:5]}...")
            self.counts = self.counts[available_species]
            print(f"Using {len(available_species)} specified species")
        else:
            if species_selection == 'prevalence':
                metric = (self.counts > 0).mean(axis=0)
                print(f"Selecting top {n_species} species by prevalence")
            elif species_selection == 'variance':
                metric = self.counts.var(axis=0)
                print(f"Selecting top {n_species} species by variance")
            elif species_selection == 'mean':
                metric = self.counts.mean(axis=0)
                print(f"Selecting top {n_species} species by mean abundance")
            else:
                raise ValueError(f"Unknown species_selection: {species_selection}")
            
            top_species = metric.nlargest(n_species).index
            self.counts = self.counts[top_species]
        
        # === METADATA SELECTION ===
        if use_metadata:
            default_meta_cols = ['age', 'BMI', 'visit_number', 'days_from_first_collection']
            
            if metadata_subset is not None:
                meta_cols = [c for c in metadata_subset if c in self.metadata.columns]
                if len(meta_cols) < len(metadata_subset):
                    missing = set(metadata_subset) - set(meta_cols)
                    print(f"Warning: {len(missing)} metadata columns not found: {missing}")
            else:
                meta_cols = [c for c in default_meta_cols if c in self.metadata.columns]
            
            if meta_cols:
                self.metadata_num = self.metadata[meta_cols].copy()
                for col in self.metadata_num.columns:
                    self.metadata_num[col].fillna(self.metadata_num[col].median(), inplace=True)
            else:
                self.metadata_num = pd.DataFrame(index=self.metadata.index)
                print("No metadata columns found/selected")
        else:
            self.metadata_num = pd.DataFrame(index=self.metadata.index)
            print("Metadata disabled")
        
        # Convert to tensors
        self.X_counts = torch.FloatTensor(self.counts.values)
        
        if len(self.metadata_num.columns) > 0:
            self.X_metadata = torch.FloatTensor(self.metadata_num.values)
            self.metadata_mean = self.X_metadata.mean(dim=0, keepdim=True)
            self.metadata_std = self.X_metadata.std(dim=0, keepdim=True) + 1e-8
            self.X_metadata = (self.X_metadata - self.metadata_mean) / self.metadata_std
        else:
            self.X_metadata = torch.zeros(len(self.counts), 0)
            self.metadata_mean = torch.zeros(1, 0)
            self.metadata_std = torch.ones(1, 0)
        
        self.species_names = list(self.counts.columns)
        self.metadata_names = list(self.metadata_num.columns)
        
        print(f"\n=== Dataset Summary ===")
        print(f"Samples: {len(self)}")
        print(f"Species: {self.counts.shape[1]}")
        print(f"Metadata features: {self.metadata_num.shape[1]}")
        if len(self.metadata_names) > 0:
            print(f"  Metadata columns: {', '.join(self.metadata_names)}")
        print(f"Zero proportion: {(self.counts == 0).sum().sum() / self.counts.size:.2%}")
        print(f"Mean count per sample: {self.counts.sum(axis=1).mean():.1f}")
        print(f"Mean reads per species: {self.counts.mean().mean():.2f}")
    
    def __len__(self):
        return len(self.counts)
    
    def __getitem__(self, idx):
        return self.X_counts[idx], self.X_metadata[idx]
    
    def get_species_by_pattern(self, pattern: str) -> List[str]:
        """Helper to get species names matching a pattern"""
        import re
        regex = re.compile(pattern, re.IGNORECASE)
        matching = [s for s in self.counts.columns if regex.search(s)]
        return matching


# ===========================
# TRAINING SCRIPT WITH PRESETS
# ===========================

def get_preset_config(preset: str) -> Dict:
    configs = {
        'quick': {
            'n_species': 10,
            'use_metadata': False,
            'latent_dim': 16,
            'hidden_dims': [64, 32],
            'batch_size': 64,
            'n_epochs': 30,
            'description': 'Quick test - 10 species, no metadata'
        },
        'small': {
            'n_species': 20,
            'use_metadata': True,
            'metadata_subset': ['age', 'BMI'],
            'latent_dim': 24,
            'hidden_dims': [96, 48],
            'batch_size': 32,
            'n_epochs': 50,
            'description': 'Small model - 20 species, basic metadata'
        },
        'medium': {
            'n_species': 50,
            'use_metadata': True,
            'metadata_subset': None,
            'latent_dim': 32,
            'hidden_dims': [128, 64],
            'batch_size': 32,
            'n_epochs': 100,
            'description': 'Medium model - 50 species, full metadata'
        },
        'large': {
            'n_species': 100,
            'use_metadata': True,
            'metadata_subset': None,
            'latent_dim': 48,
            'hidden_dims': [192, 96],
            'batch_size': 16,
            'n_epochs': 150,
            'description': 'Large model - 100 species, full metadata'
        },
        'full': {
            'n_species': None,
            'use_metadata': True,
            'metadata_subset': None,
            'latent_dim': 64,
            'hidden_dims': [256, 128],
            'batch_size': 16,
            'n_epochs': 200,
            'description': 'Full model - all species, full metadata'
        }
    }
    
    if preset not in configs:
        raise ValueError(f"Unknown preset '{preset}'. Choose from: {list(configs.keys())}")
    
    return configs[preset]


def train_zinb_vae(counts_csv: str = './data/hmp_ibd/hmp_ibd_counts.csv',
                   metadata_csv: str = './data/hmp_ibd/hmp_ibd_metadata.csv',
                   preset: str = 'medium',
                   species_subset: Optional[List[str]] = None,
                   n_species: Optional[int] = None,
                   species_selection: str = 'prevalence',
                   metadata_subset: Optional[List[str]] = None,
                   use_metadata: Optional[bool] = None,
                   latent_dim: Optional[int] = None,
                   hidden_dims: Optional[List[int]] = None,
                   batch_size: Optional[int] = None,
                   n_epochs: Optional[int] = None,
                   save_name: Optional[str] = None):
    # Load preset config
    config = get_preset_config(preset)
    print(f"\n{'='*60}")
    print(f"Preset: {preset}")
    print(f"Description: {config['description']}")
    print(f"{'='*60}\n")
    
    if n_species is not None:
        config['n_species'] = n_species
    if use_metadata is not None:
        config['use_metadata'] = use_metadata
    if metadata_subset is not None:
        config['metadata_subset'] = metadata_subset
    if latent_dim is not None:
        config['latent_dim'] = latent_dim
    if hidden_dims is not None:
        config['hidden_dims'] = hidden_dims
    if batch_size is not None:
        config['batch_size'] = batch_size
    if n_epochs is not None:
        config['n_epochs'] = n_epochs
    
    dataset = MicrobiomeCountDataset(
        counts_csv=counts_csv,
        metadata_csv=metadata_csv,
        species_subset=species_subset,
        n_species=config['n_species'],
        species_selection=species_selection,
        metadata_subset=config.get('metadata_subset'),
        use_metadata=config['use_metadata']
    )
    
    train_loader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)
    
    model = ZINB_VAE(
        n_species=dataset.X_counts.shape[1],
        n_metadata=dataset.X_metadata.shape[1],
        latent_dim=config['latent_dim'],
        hidden_dims=config['hidden_dims']
    )
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"\n=== Model Architecture ===")
    print(f"Input dim: {model.input_dim} ({model.n_species} species + {model.n_metadata} metadata)")
    print(f"Latent dim: {model.latent_dim}")
    print(f"Hidden dims: {config['hidden_dims']}")
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Device: {device}")
    
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    
    beta_max = 1.0
    beta_min = 0.0
    n_epochs = config['n_epochs']
    
    print(f"\n=== Training ===")
    print(f"Epochs: {n_epochs}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Batches per epoch: {len(train_loader)}\n")
    
    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        total_recon_counts = 0
        total_kl = 0
        
        beta = min(beta_max, beta_min + (beta_max - beta_min) * epoch / (n_epochs * 0.5))
        
        for x_counts, x_metadata in train_loader:
            x_counts = x_counts.to(device)
            x_metadata = x_metadata.to(device)
            
            optimizer.zero_grad()
            
            x_input = torch.cat([x_counts, x_metadata], dim=1)
            outputs = model(x_input)
            loss_dict = model.loss_function(x_counts, x_metadata, outputs, beta=beta)
            
            loss = loss_dict['loss']
            loss.backward()
            
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            
            total_loss += loss.item()
            total_recon_counts += loss_dict['recon_counts'].item()
            total_kl += loss_dict['kl_loss'].item()
        
        avg_loss = total_loss / len(train_loader)
        avg_recon = total_recon_counts / len(train_loader)
        avg_kl = total_kl / len(train_loader)
        
        if epoch % 10 == 0 or epoch == n_epochs - 1:
            print(f"Epoch {epoch:3d}/{n_epochs} | Loss: {avg_loss:.4f} | "
                  f"Recon: {avg_recon:.4f} | KL: {avg_kl:.4f} | Beta: {beta:.3f}")
    
    os.makedirs('models', exist_ok=True)
    save_path = f'models/{save_name or f"zinb_vae_{preset}"}.pt'
    
    torch.save({
        'model_state_dict': model.state_dict(),
        'config': config,
        'preset': preset,
        'n_species': dataset.X_counts.shape[1],
        'n_metadata': dataset.X_metadata.shape[1],
        'metadata_mean': dataset.metadata_mean,
        'metadata_std': dataset.metadata_std,
        'species_names': dataset.species_names,
        'metadata_names': dataset.metadata_names,
        'species_selection': species_selection
    }, save_path)
    
    print(f"\n✓ Training complete!")
    print(f"✓ Model saved to: {save_path}")
    
    return model, dataset


def generate_synthetic_data(model_path: str, n_samples: int = 1000):
    """Generate synthetic data from trained model"""
    checkpoint = torch.load(model_path)
    
    model = ZINB_VAE(
        n_species=checkpoint['n_species'],
        n_metadata=checkpoint['n_metadata'],
        latent_dim=checkpoint['config']['latent_dim'],
        hidden_dims=checkpoint['config']['hidden_dims']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print(f"Generating {n_samples} synthetic samples...")
    counts, metadata = model.sample(n_samples, device=device)
    
    counts_np = counts.cpu().numpy()
    synthetic_counts = pd.DataFrame(counts_np, columns=checkpoint['species_names'])
    
    if metadata is not None and checkpoint['n_metadata'] > 0:
        metadata_mean = checkpoint['metadata_mean'].cpu()
        metadata_std = checkpoint['metadata_std'].cpu()
        metadata_np = (metadata.cpu() * metadata_std + metadata_mean).numpy()
        synthetic_metadata = pd.DataFrame(metadata_np, columns=checkpoint['metadata_names'])
    else:
        synthetic_metadata = None
    
    preset = checkpoint.get('preset', 'custom')
    synthetic_counts.to_csv(f'synthetic_counts_{preset}.csv', index=False)
    if synthetic_metadata is not None:
        synthetic_metadata.to_csv(f'synthetic_metadata_{preset}.csv', index=False)
    
    print(f"✓ Saved: synthetic_counts_{preset}.csv")
    if synthetic_metadata is not None:
        print(f"✓ Saved: synthetic_metadata_{preset}.csv")
    
    return synthetic_counts, synthetic_metadata


# ===========================
# EXAMPLE USAGE
# ===========================

if __name__ == '__main__':
    
    print("\n" + "="*60)
    print("EXAMPLE 1: Quick test")
    print("="*60)
    model_quick, dataset_quick = train_zinb_vae(preset='quick')
    
    print("\n" + "="*60)
    print("EXAMPLE 2: Medium model")
    print("="*60)
    model_medium, dataset_medium = train_zinb_vae(preset='medium')
    
    print("\n" + "="*60)
    print("EXAMPLE 3: Custom - specific species")
    print("="*60)
    
    temp_dataset = MicrobiomeCountDataset(
        './data/hmp_ibd/hmp_ibd_counts.csv',
        './data/hmp_ibd/hmp_ibd_metadata.csv',
        n_species=10
    )
    
    bacteroides_species = temp_dataset.get_species_by_pattern('Bacteroides')
    print(f"Found {len(bacteroides_species)} Bacteroides species")
    
    model_custom, dataset_custom = train_zinb_vae(
        preset='small',
        species_subset=bacteroides_species[:15],
        save_name='zinb_vae_bacteroides'
    )
    
    print("\n" + "="*60)
    print("EXAMPLE 4: Generate synthetic data")
    print("="*60)
    synthetic_counts, synthetic_metadata = generate_synthetic_data(
        'models/zinb_vae_medium.pt',
        n_samples=50000
    )
    
    real_counts = dataset_medium.counts
    print(f"\n=== Quality Check ===")
    print(f"Real zero prop: {(real_counts == 0).sum().sum() / real_counts.size:.2%}")
    print(f"Synthetic zero prop: {(synthetic_counts == 0).sum().sum() / synthetic_counts.size:.2%}")
    print(f"Real mean count: {real_counts.values.mean():.2f}")
    print(f"Synthetic mean count: {synthetic_counts.values.mean():.2f}")