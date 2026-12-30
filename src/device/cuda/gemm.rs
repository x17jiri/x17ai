//------------------------------------------------------------------------------
//
// Copyright 2025 Jiri Bobek. All rights reserved.
// License: GPL 3.0 or later. See LICENSE.txt for details.
//
//------------------------------------------------------------------------------

use std::borrow::Cow;
use std::ffi::c_void;
use std::hint::cold_path;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use askama::Template;
use serde::Deserialize;

use crate::device::cuda::gemm_templates::{BasicGemmCommonTemplate, BasicGemmKernelTemplate, BasicGemmMetaTemplate, BasicGemmWriterTemplate};
use crate::{Diagnostics, ErrPack, KernelGeneratorError, TensorOpError};
use crate::dtype::DType;
use crate::tensor::Tensor;

use super::graph::{Direct, GraphKernel, LaunchTarget};
use super::lion::Lion;
use super::{CudaDevice, cuda_shim::CudaKernel, kernel_build, tensor_check};

//--------------------------------------------------------------------------------------------------

pub struct Scale {
	pub value: f64,
	pub description: Cow<'static, str>,
}

pub struct ScaleConfig {
	pub inp_scale: Scale,
	pub out_scale: Scale,
}

pub struct RMSNormConfig {
	pub eps: f64,
	pub head_dim: usize,
	pub sep_dim: usize,
	/// Number of (head_dim + sep_dim) groups. Trailing heads use suffix_out_scale.
	pub n_heads: usize,

	pub inp_scale: Scale,
	pub head_out_scale: Scale,
	pub sep_out_scale: Scale,
	pub suffix_out_scale: Scale,
}

pub struct ResidualConfig {
	pub inp_scale: Scale,
	pub out_scale: Scale,
}

pub struct GeGluConfig {
	pub inp_scale: Scale,
	pub out_scale: Scale,
}

//--------------------------------------------------------------------------------------------------

pub struct GemmInputConfig {
	pub dtype: DType,
	pub cols: usize,
	pub rows: Option<NonZeroUsize>,
	pub trans: bool,
}

pub struct GemmConfig {
	pub a: GemmInputConfig,
	pub b: GemmInputConfig,
	pub c_dtype: DType,
}

pub trait EpilogueConfig {
	fn is_c_dtype_allowed(&self, c_dtype: DType) -> bool;

	fn writer_template(&self, c_cols: Option<NonZeroUsize>, c_dtype: DType) -> BasicGemmWriterTemplate;
}

impl EpilogueConfig for ScaleConfig {
	fn is_c_dtype_allowed(&self, c_dtype: DType) -> bool {
		matches!(c_dtype, DType::Int8 | DType::E4m3 | DType::Bf16 | DType::F32)
	}

	fn writer_template(&self, _c_cols: Option<NonZeroUsize>, c_dtype: DType) -> BasicGemmWriterTemplate {
		if !self.inp_scale.value.is_finite() || !self.out_scale.value.is_finite() {
			todo!("error for invalid values");
		}

		BasicGemmWriterTemplate {
			use_l2_norm: false,
			use_geglu: false,
			use_residual: false,
			c_type: match c_dtype {
				DType::F32 => "f32",
				DType::Bf16 => "bf16",
				DType::E4m3 => "b8::E4m3",
				_ => "i8",
			},
			store_type: if c_dtype == DType::E4m3 { "b8::E4m3Store" } else { "b8::I8Store" },
			c_stride_expr: if c_dtype == DType::F32 { "B_COLS" } else { "b_rows" },
			head_dim: 0,
			sep_dim: 0,
			n_heads: 0,
			eps_val: String::new(),
			head_scale_val: String::new(),
			head_scale_dscr: String::new(),
			sep_scale_val: String::new(),
			sep_scale_dscr: String::new(),
			inp_scale_val: format_cpp_f64(self.inp_scale.value),
			inp_scale_dscr: self.inp_scale.description.as_ref().to_owned(),
			out_scale_val: format_cpp_f64(self.out_scale.value),
			out_scale_dscr: self.out_scale.description.as_ref().to_owned(),
			has_rrms_output: false,
			has_residual_input: false,
		}
	}
}

impl EpilogueConfig for RMSNormConfig {
	fn is_c_dtype_allowed(&self, c_dtype: DType) -> bool {
		c_dtype == DType::Int8
	}

	fn writer_template(&self, _c_cols: Option<NonZeroUsize>, _c_dtype: DType) -> BasicGemmWriterTemplate {
		if !self.eps.is_finite() || self.eps < 0.0
			|| !self.inp_scale.value.is_finite()
			|| !self.head_out_scale.value.is_finite()
			|| !self.sep_out_scale.value.is_finite()
			|| !self.suffix_out_scale.value.is_finite() {
			todo!("error for invalid values");
		}

		if self.head_dim % 32 != 0 || self.sep_dim % 32 != 0 {
			todo!("support RMSNorm GEMM epilogue dimensions that are not multiples of 32");
		}

		// Note: Other HEAD_DIM and SEP_DIM constraints depend on N_PER_WARP,
		// which is unknown at this point. We could get it from meta.json after the compilation,
		// but the compilation will fail if the constraints are not met.

		#[allow(clippy::cast_precision_loss)]
		BasicGemmWriterTemplate {
			use_l2_norm: true,
			use_geglu: false,
			use_residual: false,
			c_type: "i8",
			store_type: "b8::I8Store",
			c_stride_expr: "b_rows",
			head_dim: self.head_dim,
			sep_dim: self.sep_dim,
			n_heads: self.n_heads,
			eps_val: format_cpp_f64(self.eps),
			head_scale_val: format_cpp_f64(self.head_out_scale.value * f64::sqrt(self.head_dim as f64)),
			head_scale_dscr: format!(
				"({}) * sqrt({})",
				self.head_out_scale.description.as_ref(),
				self.head_dim,
			),
			sep_scale_val: format_cpp_f64(self.inp_scale.value * self.sep_out_scale.value),
			sep_scale_dscr: format!(
				"({}) * ({})",
				self.inp_scale.description.as_ref(),
				self.sep_out_scale.description.as_ref(),
			),
			inp_scale_val: String::new(),
			inp_scale_dscr: String::new(),
			out_scale_val: format_cpp_f64(self.suffix_out_scale.value * f64::sqrt(self.head_dim as f64)),
			out_scale_dscr: format!("({}) * sqrt({})", self.suffix_out_scale.description, self.head_dim),
			has_rrms_output: true,
			has_residual_input: false,
		}
	}
}

impl EpilogueConfig for ResidualConfig {
	fn is_c_dtype_allowed(&self, c_dtype: DType) -> bool {
		c_dtype == DType::Int8 || c_dtype == DType::E4m3
	}

	fn writer_template(&self, c_cols: Option<NonZeroUsize>, c_dtype: DType) -> BasicGemmWriterTemplate {
		if !self.inp_scale.value.is_finite() || self.inp_scale.value <= 0.0
			|| !self.out_scale.value.is_finite() || self.out_scale.value <= 0.0 {
			todo!("support invalid residual GEMM scale values");
		}
		let Some(c_cols) = c_cols else {
			todo!("support residual GEMM outputs with runtime column count");
		};
		if c_cols.get() % 2 != 0 {
			todo!("support residual GEMM outputs with odd pregate column count");
		}
		let (c_type, store_type) = match c_dtype {
			DType::Int8 => ("i8", "b8::I8Store"),
			DType::E4m3 => ("b8::E4m3", "b8::E4m3Store"),
			_ => todo!("support this residual GEMM output dtype"),
		};

		BasicGemmWriterTemplate {
			use_l2_norm: false,
			use_geglu: false,
			use_residual: true,
			c_type,
			store_type,
			c_stride_expr: "b_rows / 2",
			head_dim: 0,
			sep_dim: 0,
			n_heads: 0,
			eps_val: String::new(),
			head_scale_val: String::new(),
			head_scale_dscr: String::new(),
			sep_scale_val: String::new(),
			sep_scale_dscr: String::new(),
			inp_scale_val: format_cpp_f64(self.inp_scale.value),
			inp_scale_dscr: self.inp_scale.description.as_ref().to_owned(),
			out_scale_val: format_cpp_f64(self.out_scale.value),
			out_scale_dscr: self.out_scale.description.as_ref().to_owned(),
			has_rrms_output: false,
			has_residual_input: true,
		}
	}
}

impl EpilogueConfig for GeGluConfig {
	fn is_c_dtype_allowed(&self, c_dtype: DType) -> bool {
		matches!(c_dtype, DType::E4m3 | DType::Bf16)
	}

	fn writer_template(&self, c_cols: Option<NonZeroUsize>, c_dtype: DType) -> BasicGemmWriterTemplate {
		if !self.inp_scale.value.is_finite() || self.inp_scale.value <= 0.0 {
			todo!("support invalid GeGLU input scale values");
		}
		if !self.out_scale.value.is_finite() || self.out_scale.value <= 0.0 {
			todo!("support invalid GeGLU output scale values");
		}
		let Some(c_cols) = c_cols else {
			todo!("support GeGLU GEMM outputs with runtime column count");
		};
		if c_cols.get() % 2 != 0 {
			todo!("support GeGLU GEMM outputs with odd pregate column count");
		}

		BasicGemmWriterTemplate {
			use_l2_norm: false,
			use_geglu: true,
			use_residual: false,
			c_type: if c_dtype == DType::Bf16 { "bf16" } else { "b8::E4m3" },
			store_type: "b8::E4m3Store",
			c_stride_expr: "b_rows / 2",
			head_dim: 0,
			sep_dim: 0,
			n_heads: 0,
			eps_val: String::new(),
			head_scale_val: String::new(),
			head_scale_dscr: String::new(),
			sep_scale_val: String::new(),
			sep_scale_dscr: String::new(),
			inp_scale_val: format_cpp_f64(self.inp_scale.value),
			inp_scale_dscr: self.inp_scale.description.as_ref().to_owned(),
			out_scale_val: format_cpp_f64(self.out_scale.value),
			out_scale_dscr: self.out_scale.description.as_ref().to_owned(),
			has_rrms_output: false,
			has_residual_input: false,
		}
	}
}

fn format_cpp_f64(value: f64) -> String {
	format!("{value:.17e}")
}

//--------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub struct NoExtraArgs<'a> {
	phantom: PhantomData<&'a ()>,
}

impl<'a> NoExtraArgs<'a> {
	pub fn new() -> Self {
		Self { phantom: PhantomData }
	}
}

pub struct RMSNormExtraArgs<'a> {
	/// One multiplier per learned K and trailing positional V. Omit for recomputation.
	pub rrms: Option<&'a Tensor>,
}

impl<'a> RMSNormExtraArgs<'a> {
	pub fn new(rrms: &'a Tensor) -> Self {
		Self { rrms: Some(rrms) }
	}
}

pub struct ResidualExtraArgs<'a> {
	pub residual: &'a Tensor,
	pub backvec: &'a Tensor,
}

impl<'a> ResidualExtraArgs<'a> {
	pub fn new(residual: &'a Tensor, backvec: &'a Tensor) -> Self {
		Self { residual, backvec }
	}
}

#[derive(Clone, Copy)]
pub struct GemmArgs<'a, Epilogue: GemmEpilogue> {
	pub a: &'a Tensor,
	pub b: &'a Tensor,
	pub c: &'a Tensor,
	pub extra: Epilogue::ExtraArgs<'a>,
}

//--------------------------------------------------------------------------------------------------

pub trait GemmLauncher<Epilogue: GemmEpilogue>: Sized {
	fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		epilogue_config: &Epilogue::Config,
		cubin_path: &Path,
		config_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError>;

	fn launch<'a>(&'a self, args: GemmArgs<'a, Epilogue>) -> Result<(), ErrPack<TensorOpError>> {
		self.submit(args, Direct)
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, Epilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>>;
}

pub trait GemmEpilogue: Sized {
	const WEIGHT_GRAD: bool = false;
	const LION: bool = false;
	const ADD: bool = false;
	type Config: EpilogueConfig;
	type Launcher: GemmLauncher<Self>;
	type ExtraArgs<'a>;
}

/// ADD accumulates a BF16 input gradient into C after applying the projection scale.
pub struct ScaleEpilogue<const ADD: bool = false>;
pub struct WeightGradEpilogue;
pub struct LionEpilogue;
pub struct RMSNormEpilogue;
pub struct ResidualEpilogue;
pub struct GeGluEpilogue;

pub struct GeGluExtraArgs<'a> {
	/// Optional forward output, required backward input. Interleaved BF16 gate and linear factors.
	pub backvec: Option<&'a Tensor>,
}

pub struct WeightGradExtraArgs<'a> {
	/// Required for E4M3 gradients. BF16 gradients already include the token scale.
	pub grad_scale: Option<&'a Tensor>,
}

/// C holds the old INT8 weights. The kernel updates all three buffers in place.
pub struct LionExtraArgs<'a> {
	pub grad_scale: Option<&'a Tensor>,
	pub remainder: &'a Tensor,
	pub momentum: &'a Tensor,
	pub params: Lion,
}

impl GemmEpilogue for LionEpilogue {
	const WEIGHT_GRAD: bool = true;
	const LION: bool = true;
	type Config = ScaleConfig;
	type Launcher = BasicGemmLauncher;
	type ExtraArgs<'a> = LionExtraArgs<'a>;
}

impl GemmEpilogue for WeightGradEpilogue {
	const WEIGHT_GRAD: bool = true;
	type Config = ScaleConfig;
	type Launcher = BasicGemmLauncher;
	type ExtraArgs<'a> = WeightGradExtraArgs<'a>;
}

impl<const ADD: bool> GemmEpilogue for ScaleEpilogue<ADD> {
	const ADD: bool = ADD;
	type Config = ScaleConfig;
	type Launcher = BasicGemmLauncher;
	type ExtraArgs<'a> = NoExtraArgs<'a>;
}

impl GemmEpilogue for RMSNormEpilogue {
	type Config = RMSNormConfig;
	type Launcher = RMSNormGemmLauncher;
	type ExtraArgs<'a> = RMSNormExtraArgs<'a>;
}

impl GemmEpilogue for ResidualEpilogue {
	type Config = ResidualConfig;
	type Launcher = ResidualGemmLauncher;
	type ExtraArgs<'a> = ResidualExtraArgs<'a>;
}

impl GemmEpilogue for GeGluEpilogue {
	type Config = GeGluConfig;
	type Launcher = GeGluGemmLauncher;
	type ExtraArgs<'a> = GeGluExtraArgs<'a>;
}

//--------------------------------------------------------------------------------------------------

pub struct GemmKernel<Epilogue: GemmEpilogue> {
	pub name: String,
	pub dir_path: PathBuf,
	pub common_path: PathBuf,
	pub kernel_path: PathBuf,
	pub ptx_path: PathBuf,
	pub cubin_path: PathBuf,
	pub meta_path: PathBuf,
	pub meta_exe_path: PathBuf,
	pub meta_json_path: PathBuf,
	pub launcher: Epilogue::Launcher,
	b_trans: bool,
}

impl<'a, E: GemmEpilogue> GraphKernel<'a> for GemmKernel<E> {
	type Args = GemmArgs<'a, E>;

	fn submit<T: LaunchTarget<'a>>(
		&'a self, args: Self::Args, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		self.launcher.submit(args, target)
	}
}

impl<Epilogue: GemmEpilogue> GemmKernel<Epilogue> {
	pub fn new(
		device: Rc<CudaDevice>,
		kernel_name: impl AsRef<str>,
		gemm_config: &GemmConfig,
		epilogue_config: &Epilogue::Config,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let kernel_name = kernel_name.as_ref();
		if kernel_name.is_empty()
			|| kernel_name == "."
			|| kernel_name == ".."
			|| kernel_name.contains('/')
			|| kernel_name.contains('\\')
		{
			cold_path();
			diag.add_error(format!("invalid GEMM kernel name {kernel_name:?}"));
			return Err(KernelGeneratorError);
		}

		let dir_path = Path::new("cache").join("kernels").join(kernel_name);
		match std::fs::create_dir_all(&dir_path) {
			Ok(()) => {},
			Err(err) => {
				cold_path();
				diag.add_error(format!(
					"failed to create kernel cache directory {}: {err}",
					dir_path.display(),
				));
				return Err(KernelGeneratorError);
			},
		}

		let common_path = dir_path.join("common.cuh");
		let kernel_path = dir_path.join("kernel.cu");
		let ptx_path = dir_path.join("kernel.ptx");
		let cubin_path = dir_path.join("kernel.cubin");
		let meta_path = dir_path.join("meta.cu");
		let meta_exe_path = dir_path.join("meta");
		let meta_json_path = dir_path.join("meta.json");

		Self::generate_sources(
			gemm_config, epilogue_config,
			&common_path, &kernel_path, &meta_path,
			diag
		)?;
		kernel_build::compile_kernel_ptx(&kernel_path, &ptx_path, diag)?;
		kernel_build::compile_kernel_cubin(&ptx_path, &cubin_path, diag)?;
		kernel_build::compile_meta_exe(&meta_path, &meta_exe_path, diag)?;
		kernel_build::run_meta_exe(&meta_exe_path, &meta_json_path, diag)?;

		// TODO - if we have c_rows/c_cols, assert they are multiple of M_PER_BLOCK/N_PER_BLOCK

		let launcher = Epilogue::Launcher::new(
			device, gemm_config, epilogue_config,
			&cubin_path, &meta_json_path, diag
		)?;

		Ok(Self {
			name: kernel_name.to_owned(),
			dir_path,
			common_path,
			kernel_path,
			ptx_path,
			cubin_path,
			meta_path,
			meta_exe_path,
			meta_json_path,
			launcher,
			b_trans: gemm_config.b.trans,
		})
	}

	pub fn launch<'a>(
		&'a self, args: GemmArgs<'a, Epilogue>
	) -> Result<(), ErrPack<TensorOpError>> {
		self.launcher.launch(args)
	}

	pub fn n_ops(&self, a: &Tensor, b: &Tensor) -> f64 {
		let n = if self.b_trans { b.size(-2) } else { b.size(-1) };
		#[allow(clippy::cast_precision_loss)]
		{ 2.0 * (a.elems() as f64) * (n as f64) }
	}

	fn generate_sources(
		gemm_config: &GemmConfig,
		epilogue_config: &dyn EpilogueConfig,
		common_path: &Path,
		kernel_path: &Path,
		meta_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<(), KernelGeneratorError> {
		if !epilogue_config.is_c_dtype_allowed(gemm_config.c_dtype) {
			todo!("support GEMM output dtype incompatible with epilogue");
		}
		let weight_grad = gemm_config.a.trans && !gemm_config.b.trans;
		if weight_grad != Epilogue::WEIGHT_GRAD {
			diag.add_error("A^T B requires a weight gradient or Lion epilogue".to_owned());
			return Err(KernelGeneratorError);
		}
		let input_grad = !gemm_config.a.trans && !gemm_config.b.trans;
		if Epilogue::ADD && !(input_grad && gemm_config.c_dtype == DType::Bf16) {
			diag.add_error("Accumulation requires a BF16 input gradient".to_owned());
			return Err(KernelGeneratorError);
		}
		let b_rows = gemm_config.b.rows;
		if weight_grad {
			let output = if Epilogue::LION { DType::Int8 } else { DType::F32 };
			if !matches!((gemm_config.a.dtype, gemm_config.b.dtype),
				(DType::E4m3 | DType::Bf16, DType::E4m3 | DType::Int8))
				|| gemm_config.c_dtype != output {
				diag.add_error(format!("A^T B requires E4M3 or BF16 gradients, E4M3 or INT8 activations, and {output} output"));
				return Err(KernelGeneratorError);
			}
		} else if input_grad {
			if !matches!(gemm_config.a.dtype, DType::E4m3 | DType::Bf16) || gemm_config.b.dtype != DType::Int8
				|| gemm_config.c_dtype != gemm_config.a.dtype
				|| b_rows.map(NonZeroUsize::get) != Some(gemm_config.a.cols)
				|| gemm_config.a.cols % 64 != 0 {
				diag.add_error("A B requires matching E4M3 or BF16 gradients and output, INT8 weights, \
					and matching inner dimensions divisible by 64".to_owned());
				return Err(KernelGeneratorError);
			}
		} else if gemm_config.a.trans || gemm_config.a.dtype == DType::Bf16 || b_rows.is_none()
			|| gemm_config.a.cols != gemm_config.b.cols || gemm_config.c_dtype == DType::F32 {
			diag.add_error("expected A B^T for forward, A^T B for weight gradients or A B for input gradients".to_owned());
			return Err(KernelGeneratorError);
		}
		if gemm_config.a.cols == 0 || gemm_config.b.cols == 0 {
			todo!("support empty GEMM dimensions");
		}

		let (a_cpp_type, a_loader) = match gemm_config.a.dtype {
			DType::Bf16 => ("bf16", "Bf16MatrixLoader"),
			DType::Int8 => ("i8", "I8MatrixLoader"),
			DType::E4m3 if weight_grad => ("b8::E4m3", "GradientMatrixLoader"),
			DType::E4m3 => ("b8::E4m3", "E4m3MatrixLoader"),
			_ => todo!("support this GEMM input A dtype"),
		};
		let (b_cpp_type, b_loader) = match gemm_config.b.dtype {
			DType::Int8 => ("i8", "I8MatrixLoader"),
			DType::E4m3 => ("b8::E4m3", "E4m3MatrixLoader"),
			_ => todo!("support this GEMM input B dtype"),
		};
		let mut writer_template = epilogue_config.writer_template(b_rows, gemm_config.c_dtype);
		if writer_template.use_geglu && (gemm_config.c_dtype == DType::Bf16) != input_grad {
			diag.add_error("GeGLU requires E4M3 forward output and BF16 backward output".to_owned());
			return Err(KernelGeneratorError);
		}
		if input_grad {
			if writer_template.use_l2_norm || writer_template.use_residual {
				diag.add_error("A B requires a scale or GeGLU backward epilogue".to_owned());
				return Err(KernelGeneratorError);
			}
			writer_template.c_stride_expr = "B_COLS";
		}

		// Only the forward, scaled E4M3 @ INT8^T projection has two
		// non-transposed fragment loads and a linear output scale.
		let use_f16 = !gemm_config.a.trans && gemm_config.b.trans
			&& gemm_config.a.dtype == DType::E4m3 && gemm_config.b.dtype == DType::Int8
			&& !writer_template.use_geglu && !writer_template.use_residual && !writer_template.use_l2_norm;
		let common = BasicGemmCommonTemplate {
			add: Epilogue::ADD,
			weight_grad,
			lion: Epilogue::LION,
			input_grad,
			bf16_grad: gemm_config.a.dtype == DType::Bf16,
			b_cols: gemm_config.b.cols,
			a_cols: gemm_config.a.cols,
			b_rows,
			use_b16_gemm: matches!(gemm_config.a.dtype, DType::E4m3 | DType::Bf16) || gemm_config.b.dtype == DType::E4m3,
			a_loader: if use_f16 { "E4m3F16MatrixLoader" } else { a_loader },
			b_loader: if use_f16 { "I8F16MatrixLoader" } else { b_loader },
			writer: &writer_template,
		};
		kernel_build::write_generated_file(
			common_path,
			common.render().unwrap_or_else(|_| todo!("render GEMM common template")),
			diag,
		)?;

		let kernel = BasicGemmKernelTemplate {
			has_grad_scale: weight_grad && gemm_config.a.dtype == DType::E4m3,
			lion: Epilogue::LION,
			a_cols: gemm_config.a.cols,
			b_rows,
			a_cpp_type,
			b_cpp_type,
			writer: &writer_template,
		};
		kernel_build::write_generated_file(
			kernel_path,
			kernel.render().unwrap_or_else(|_| todo!("render GEMM kernel template")),
			diag,
		)?;

		let meta = BasicGemmMetaTemplate {};
		kernel_build::write_generated_file(
			meta_path,
			meta.render().unwrap_or_else(|_| todo!("render GEMM metadata template")),
			diag,
		)?;

		Ok(())
	}
}

//--------------------------------------------------------------------------------------------------

// This struct should only contain items where the source of truth naturally is the C++ CUDA code.
// We don't want to mirror these values in Rust and so will transfer them via the meta.json file.
#[derive(Deserialize)]
pub struct GemmLauncherMetadata {
	pub THREADS_PER_BLOCK: usize,
	pub SMEM_BYTES: usize,
	pub K_STEP: usize,
	pub M_PER_BLOCK: usize,
	pub N_PER_BLOCK: usize,
}

pub struct BasicGemmLauncher {
	weight_grad: bool,
	b_trans: bool,
	b_cols: usize,
	pub a_cols: usize,
	pub b_rows: Option<NonZeroUsize>,

	pub a_dtype: DType,
	pub b_dtype: DType,
	pub c_dtype: DType,

	pub metadata: GemmLauncherMetadata,
	pub device: Rc<CudaDevice>,
	pub kernel: CudaKernel,
}

impl BasicGemmLauncher {
	pub fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		cubin_path: &Path,
		metadata_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let metadata = kernel_build::read_metadata_json::<GemmLauncherMetadata>(
			metadata_path, diag
		)?;
		if metadata.THREADS_PER_BLOCK == 0
			|| metadata.K_STEP == 0
			|| !metadata.M_PER_BLOCK.is_power_of_two() // Note: this also ensures != 0
			|| !metadata.N_PER_BLOCK.is_power_of_two()
		{
			cold_path();
			let file = metadata_path.to_string_lossy();
			diag.add_error(format!("Invalid JSON metadata in {file}"));
			return Err(KernelGeneratorError);
		}

		let kernel = kernel_build::load_cubin_kernel(
			&device.stream, cubin_path, "kernel", metadata.SMEM_BYTES, diag,
		)?;

		Ok(Self {
			weight_grad: gemm_config.a.trans,
			b_trans: gemm_config.b.trans,
			b_cols: gemm_config.b.cols,
			a_cols: gemm_config.a.cols,
			b_rows: gemm_config.b.rows,

			a_dtype: gemm_config.a.dtype,
			b_dtype: gemm_config.b.dtype,
			c_dtype: gemm_config.c_dtype,

			metadata,
			device,
			kernel,
		})
	}

	fn launch_gemm<'a, T: LaunchTarget<'a>>(
		&'a self, a: &'a Tensor, b: &'a Tensor, c: &'a Tensor,
		grad_scale: Option<&'a Tensor>, lion: Option<LionExtraArgs<'a>>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let [a_rows, _a_cols] = tensor_check::matrix_shape(
			"GEMM", "a", a, [None, Some(self.a_cols)],
			&self.device, self.a_dtype
		)?;
		let [b_rows, b_cols] = tensor_check::matrix_shape(
			"GEMM", "b", b, [self.b_rows.map(NonZeroUsize::get), Some(self.b_cols)],
			&self.device, self.b_dtype
		)?;
		if grad_scale.is_some() != (self.weight_grad && self.a_dtype == DType::E4m3) {
			return Err(ErrPack::new(TensorOpError::Other,
				"Only E4M3 weight gradients require a per-token scale"));
		}
		if let Some(scale) = grad_scale {
			tensor_check::vector_shape("GEMM", "grad_scale", scale, a_rows, &self.device, DType::F32)?;
			if tensor_check::overlaps(scale, c) || scale.device_ptr().ptr.addr() % 16 != 0 {
				return Err(ErrPack::new(TensorOpError::Other,
					"Weight gradient scales must be 16-byte aligned and separate from the output"));
			}
		}
		let shape = if self.weight_grad {
			if a_rows != b_rows || a_rows % self.metadata.K_STEP != 0 {
				return Err(ErrPack::new(TensorOpError::Other, format!(
					"Weight gradient needs equal token counts divisible by {}, got {a_rows} and {b_rows}",
					self.metadata.K_STEP,
				)));
			}
			[Some(self.a_cols), Some(b_cols)]
		} else if !self.b_trans {
			[Some(a_rows), Some(b_cols)]
		} else {
			[Some(a_rows), Some(b_rows)]
		};
		let [c_rows, c_cols] = tensor_check::matrix_shape(
			"GEMM", "c", c, shape,
			&self.device, self.c_dtype
		)?;

		debug_assert!(self.metadata.M_PER_BLOCK.is_power_of_two());
		debug_assert!(self.metadata.N_PER_BLOCK.is_power_of_two());
		if c_rows & (self.metadata.M_PER_BLOCK - 1) != 0
			|| c_cols & (self.metadata.N_PER_BLOCK - 1) != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"GEMM output shape [{c_rows}, {c_cols}] must be divisible by tile shape [{}, {}]",
				self.metadata.M_PER_BLOCK, self.metadata.N_PER_BLOCK
			)));
		}

		let grid_x = c_rows >> self.metadata.M_PER_BLOCK.trailing_zeros();
		let grid_y = c_cols >> self.metadata.N_PER_BLOCK.trailing_zeros();
		let mut a_ptr = unsafe { a.device_ptr().as_ptr::<c_void>() };
		let mut a_rows_arg = a_rows;
		let mut b_ptr = unsafe { b.device_ptr().as_ptr::<c_void>() };
		let mut b_rows_arg = b_rows;
		let mut c_ptr = unsafe { c.device_ptr().as_ptr::<c_void>() };
		let mut scale_ptr = grad_scale.map(Tensor::device_ptr).map_or(std::ptr::null_mut(), |p| p.ptr);

		let mut raw_args = [
			(&raw mut a_ptr).cast::<c_void>(),
			(&raw mut a_rows_arg).cast(),
			(&raw mut b_ptr).cast(),
			(&raw mut b_rows_arg).cast(),
			(&raw mut c_ptr).cast(),
			(&raw mut scale_ptr).cast(),
			std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(),
		];
		let (mut rem, mut mom, mut params);
		let mut nargs = 5 + usize::from(grad_scale.is_some());
		if let Some(update) = lion {
			let LionExtraArgs { remainder, momentum, params: p, grad_scale } = update;
			tensor_check::matrix_shape("Lion", "remainder", remainder, shape, &self.device, DType::Int16)?;
			tensor_check::matrix_shape("Lion", "momentum", momentum, shape, &self.device, DType::Bf16)?;
			let outputs = [c, remainder, momentum];
			for (i, &out) in outputs.iter().enumerate() {
				if out.device_ptr().ptr.addr() % (if i == 0 { 4 } else { 8 }) != 0
					|| [a, b].iter().chain(grad_scale.iter()).chain(&outputs[..i]).any(|t| tensor_check::overlaps(out, t)) {
					return Err(ErrPack::new(TensorOpError::Other, "Lion buffers must be aligned and disjoint"));
				}
			}
			if !p.valid() {
				return Err(ErrPack::new(TensorOpError::Other, "Invalid Lion parameters"));
			}
			rem = remainder.device_ptr().ptr;
			mom = momentum.device_ptr().ptr;
			params = p;
			raw_args[nargs] = (&raw mut rem).cast();
			raw_args[nargs + 1] = (&raw mut mom).cast();
			raw_args[nargs + 2] = (&raw mut params).cast();
			nargs += 3;
		}
		unsafe {
			target.launch(
				&self.device, &self.kernel,
				[grid_x, grid_y, 1],
				[self.metadata.THREADS_PER_BLOCK, 1, 1],
				self.metadata.SMEM_BYTES,
				&mut raw_args[..nargs],
			)
		}
	}
}

impl<const ADD: bool> GemmLauncher<ScaleEpilogue<ADD>> for BasicGemmLauncher {
	fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		_epilogue_config: &ScaleConfig,
		cubin_path: &Path,
		config_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		Self::new(device, gemm_config, cubin_path, config_path, diag)
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, ScaleEpilogue<ADD>>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		if ADD && (tensor_check::overlaps(args.a, args.c) || tensor_check::overlaps(args.b, args.c)) {
			return Err(ErrPack::new(TensorOpError::Other, "Accumulated dX must be separate from both operands"));
		}
		self.launch_gemm(args.a, args.b, args.c, None, None, target)
	}
}

impl GemmLauncher<WeightGradEpilogue> for BasicGemmLauncher {
	fn new(
		device: Rc<CudaDevice>, gemm_config: &GemmConfig, _epilogue_config: &ScaleConfig,
		cubin_path: &Path, config_path: &Path, diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		Self::new(device, gemm_config, cubin_path, config_path, diag)
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, WeightGradEpilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		self.launch_gemm(args.a, args.b, args.c, args.extra.grad_scale, None, target)
	}
}

impl GemmLauncher<LionEpilogue> for BasicGemmLauncher {
	fn new(
		device: Rc<CudaDevice>, gemm_config: &GemmConfig, _epilogue_config: &ScaleConfig,
		cubin_path: &Path, config_path: &Path, diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		Self::new(device, gemm_config, cubin_path, config_path, diag)
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, LionEpilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		self.launch_gemm(args.a, args.b, args.c, args.extra.grad_scale, Some(args.extra), target)
	}
}

pub struct ResidualGemmLauncher {
	basic: BasicGemmLauncher,
}

impl GemmLauncher<ResidualEpilogue> for ResidualGemmLauncher {
	fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		_epilogue_config: &ResidualConfig,
		cubin_path: &Path,
		config_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let basic = BasicGemmLauncher::new(device, gemm_config, cubin_path, config_path, diag)?;
		Ok(Self { basic })
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, ResidualEpilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let basic = &self.basic;
		let GemmArgs {a, b, c, extra: ResidualExtraArgs { residual, backvec }} = args;

		let [a_rows, _a_cols] = tensor_check::matrix_shape(
			"Residual GEMM", "a", a, [None, Some(basic.a_cols)],
			&basic.device, basic.a_dtype
		)?;
		let [b_rows, _b_cols] = tensor_check::matrix_shape(
			"Residual GEMM", "b", b, [basic.b_rows.map(NonZeroUsize::get), Some(basic.a_cols)],
			&basic.device, basic.b_dtype
		)?;
		if b_rows % 2 != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"Residual GEMM requires an even raw output column count, got {b_rows}"
			)));
		}
		let output_cols = b_rows / 2;
		let [c_rows, _c_cols] = tensor_check::matrix_shape(
			"Residual GEMM", "c", c, [Some(a_rows), Some(output_cols)],
			&basic.device, basic.c_dtype
		)?;
		tensor_check::matrix_shape(
			"Residual GEMM", "residual", residual, [Some(a_rows), Some(output_cols)],
			&basic.device, DType::Int8
		)?;
		tensor_check::matrix_shape(
			"Residual GEMM", "backvec", backvec, [Some(a_rows), Some(b_rows)],
			&basic.device, DType::E4m3
		)?;

		debug_assert!(basic.metadata.M_PER_BLOCK.is_power_of_two());
		debug_assert!(basic.metadata.N_PER_BLOCK.is_power_of_two());
		debug_assert!(basic.metadata.N_PER_BLOCK > 1);
		let raw_c_cols = b_rows;
		if c_rows & (basic.metadata.M_PER_BLOCK - 1) != 0
			|| raw_c_cols & (basic.metadata.N_PER_BLOCK - 1) != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"Residual GEMM raw output shape [{c_rows}, {b_rows}] must be divisible by tile shape [{}, {}]",
				basic.metadata.M_PER_BLOCK, basic.metadata.N_PER_BLOCK
			)));
		}

		let grid_x = c_rows >> basic.metadata.M_PER_BLOCK.trailing_zeros();
		let grid_y = raw_c_cols >> basic.metadata.N_PER_BLOCK.trailing_zeros();
		let mut a_ptr = unsafe { a.device_ptr().as_ptr::<c_void>() };
		let mut a_rows_arg = a_rows;
		let mut b_ptr = unsafe { b.device_ptr().as_ptr::<c_void>() };
		let mut b_rows_arg = b_rows;
		let mut c_ptr = unsafe { c.device_ptr().as_ptr::<c_void>() };
		let mut residual_ptr = unsafe { residual.device_ptr().as_ptr::<c_void>() };
		let mut backvec_ptr = unsafe { backvec.device_ptr().as_ptr::<c_void>() };

		// TODO - use struct instead of array of pointers
		let mut raw_args = [
			(&raw mut a_ptr).cast::<c_void>(),
			(&raw mut a_rows_arg).cast::<c_void>(),
			(&raw mut b_ptr).cast::<c_void>(),
			(&raw mut b_rows_arg).cast::<c_void>(),
			(&raw mut c_ptr).cast::<c_void>(),
			(&raw mut residual_ptr).cast::<c_void>(),
			(&raw mut backvec_ptr).cast::<c_void>(),
		];
		unsafe {
			target.launch(
				&basic.device, &basic.kernel,
				[grid_x, grid_y, 1],
				[basic.metadata.THREADS_PER_BLOCK, 1, 1],
				basic.metadata.SMEM_BYTES,
				&mut raw_args,
			)
		}
	}
}

pub struct GeGluGemmLauncher {
	basic: BasicGemmLauncher,
	backward: bool,
}

impl GemmLauncher<GeGluEpilogue> for GeGluGemmLauncher {
	fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		_epilogue_config: &GeGluConfig,
		cubin_path: &Path,
		config_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let basic = BasicGemmLauncher::new(device, gemm_config, cubin_path, config_path, diag)?;
		Ok(Self { basic, backward: !gemm_config.b.trans })
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, GeGluEpilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let basic = &self.basic;
		let GemmArgs {a, b, c, extra: GeGluExtraArgs { backvec }} = args;

		let [a_rows, _a_cols] = tensor_check::matrix_shape(
			"GEMM", "a", a, [None, Some(basic.a_cols)],
			&basic.device, basic.a_dtype
		)?;
		let [b_rows, _b_cols] = tensor_check::matrix_shape(
			"GEMM", "b", b, [basic.b_rows.map(NonZeroUsize::get), Some(basic.b_cols)],
			&basic.device, basic.b_dtype
		)?;
		if b_rows % 2 != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"GeGLU GEMM requires an even raw output column count, got {b_rows}"
			)));
		}
		// The forward epilogue contracts pairs. Backward expands each dF
		// accumulator into two preactivation gradients.
		let raw_c_cols = if self.backward { basic.b_cols } else { b_rows };
		let pair_cols = if self.backward { 2 * raw_c_cols } else { raw_c_cols };
		let output_cols = if self.backward { pair_cols } else { raw_c_cols / 2 };
		if let Some(backvec) = backvec {
			tensor_check::matrix_shape(
				"GeGLU GEMM", "backvec", backvec, [Some(a_rows), Some(pair_cols)],
				&basic.device, DType::Bf16
			)?;
			if tensor_check::overlaps(c, backvec) && (!self.backward || c.device_ptr() != backvec.device_ptr()) {
				return Err(ErrPack::new(TensorOpError::Other, "Only an exact in-place dZ write may overlap the GeGLU factors"));
			}
		} else if self.backward {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, "GeGLU backward requires saved factors".to_owned()));
		}
		let [c_rows, _c_cols] = tensor_check::matrix_shape(
			"GEMM", "c", c, [Some(a_rows), Some(output_cols)],
			&basic.device, basic.c_dtype
		)?;

		debug_assert!(basic.metadata.M_PER_BLOCK.is_power_of_two());
		debug_assert!(basic.metadata.N_PER_BLOCK.is_power_of_two());
		debug_assert!(basic.metadata.N_PER_BLOCK > 1);
		if c_rows & (basic.metadata.M_PER_BLOCK - 1) != 0
			|| raw_c_cols & (basic.metadata.N_PER_BLOCK - 1) != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"GeGLU GEMM raw output shape [{c_rows}, {raw_c_cols}] must be divisible by tile shape [{}, {}]",
				basic.metadata.M_PER_BLOCK, basic.metadata.N_PER_BLOCK
			)));
		}

		let grid_x = c_rows >> basic.metadata.M_PER_BLOCK.trailing_zeros();
		let grid_y = raw_c_cols >> basic.metadata.N_PER_BLOCK.trailing_zeros();
		let mut a_ptr = unsafe { a.device_ptr().as_ptr::<c_void>() };
		let mut a_rows_arg = a_rows;
		let mut b_ptr = unsafe { b.device_ptr().as_ptr::<c_void>() };
		let mut b_rows_arg = b_rows;
		let mut c_ptr = unsafe { c.device_ptr().as_ptr::<c_void>() };
		let mut backvec_ptr = backvec.map_or(std::ptr::null_mut(), |t| unsafe {
			t.device_ptr().as_ptr::<c_void>()
		});

		// TODO - use struct instead of array of pointers
		let mut raw_args = [
			(&raw mut a_ptr).cast::<c_void>(),
			(&raw mut a_rows_arg).cast::<c_void>(),
			(&raw mut b_ptr).cast::<c_void>(),
			(&raw mut b_rows_arg).cast::<c_void>(),
			(&raw mut c_ptr).cast::<c_void>(),
			(&raw mut backvec_ptr).cast::<c_void>(),
		];
		unsafe {
			target.launch(
				&basic.device, &basic.kernel,
				[grid_x, grid_y, 1],
				[basic.metadata.THREADS_PER_BLOCK, 1, 1],
				basic.metadata.SMEM_BYTES,
				&mut raw_args,
			)
		}
	}
}

pub struct RMSNormGemmLauncher {
	basic: BasicGemmLauncher,
	head_dim: usize,
	sep_dim: usize,
	n_heads: usize,
}

impl GemmLauncher<RMSNormEpilogue> for RMSNormGemmLauncher {
	fn new(
		device: Rc<CudaDevice>,
		gemm_config: &GemmConfig,
		epilogue_config: &RMSNormConfig,
		cubin_path: &Path,
		config_path: &Path,
		diag: &mut Diagnostics,
	) -> Result<Self, KernelGeneratorError> {
		let basic = BasicGemmLauncher::new(device, gemm_config, cubin_path, config_path, diag)?;
		Ok(Self {
			basic,
			head_dim: epilogue_config.head_dim,
			sep_dim: epilogue_config.sep_dim,
			n_heads: epilogue_config.n_heads,
		})
	}

	fn submit<'a, T: LaunchTarget<'a>>(
		&'a self, args: GemmArgs<'a, RMSNormEpilogue>, target: T,
	) -> Result<T::Output, ErrPack<TensorOpError>> {
		let Self {ref basic, head_dim, sep_dim, n_heads} = *self;
		let GemmArgs {a, b, c, extra: RMSNormExtraArgs { rrms }} = args;

		let [a_rows, _a_cols] = tensor_check::matrix_shape(
			"GEMM", "a", a, [None, Some(basic.a_cols)],
			&basic.device, basic.a_dtype
		)?;
		let [b_rows, _b_cols] = tensor_check::matrix_shape(
			"GEMM", "b", b, [basic.b_rows.map(NonZeroUsize::get), Some(basic.a_cols)],
			&basic.device, basic.b_dtype
		)?;
		let [c_rows, c_cols] = tensor_check::matrix_shape(
			"GEMM", "c", c, [Some(a_rows), Some(b_rows)],
			&basic.device, basic.c_dtype
		)?;

		debug_assert!(basic.metadata.M_PER_BLOCK.is_power_of_two());
		debug_assert!(basic.metadata.N_PER_BLOCK.is_power_of_two());
		if c_rows & (basic.metadata.M_PER_BLOCK - 1) != 0
			|| c_cols & (basic.metadata.N_PER_BLOCK - 1) != 0 {
			cold_path();
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"GEMM output shape [{c_rows}, {c_cols}] must be divisible by tile shape [{}, {}]",
				basic.metadata.M_PER_BLOCK, basic.metadata.N_PER_BLOCK
			)));
		}

		let chunk = head_dim + sep_dim;
		if head_dim == 0 || sep_dim != head_dim || n_heads > b_rows / chunk
			|| (n_heads * chunk) % basic.metadata.N_PER_BLOCK != 0
		{
			return Err(ErrPack::new(TensorOpError::Other, format!(
				"RMSNorm requires {n_heads} groups of {chunk} columns to fit in {b_rows} outputs and end on a tile boundary"
			)));
		}
		if let Some(rrms) = rrms {
			// Each pair contributes one multiplier, as does each unpaired suffix head.
			let rrms_cols = n_heads + (b_rows - n_heads * chunk) / head_dim;
			tensor_check::matrix_shape(
				"GEMM", "rrms", rrms, [Some(a_rows), Some(rrms_cols)],
				&basic.device, DType::F32
			)?;
		}

		let grid_x = c_rows >> basic.metadata.M_PER_BLOCK.trailing_zeros();
		let grid_y = c_cols >> basic.metadata.N_PER_BLOCK.trailing_zeros();
		let mut a_ptr = unsafe { a.device_ptr().as_ptr::<c_void>() };
		let mut a_rows_arg = a_rows;
		let mut b_ptr = unsafe { b.device_ptr().as_ptr::<c_void>() };
		let mut b_rows_arg = b_rows;
		let mut c_ptr = unsafe { c.device_ptr().as_ptr::<c_void>() };
		let mut rrms_ptr = rrms.map_or(std::ptr::null_mut(), |t| unsafe {
			t.device_ptr().as_ptr::<c_void>()
		});

		// TODO - use struct instead of array of pointers
		let mut raw_args = [
			(&raw mut a_ptr).cast::<c_void>(),
			(&raw mut a_rows_arg).cast::<c_void>(),
			(&raw mut b_ptr).cast::<c_void>(),
			(&raw mut b_rows_arg).cast::<c_void>(),
			(&raw mut c_ptr).cast::<c_void>(),
			(&raw mut rrms_ptr).cast::<c_void>(),
		];
		unsafe {
			target.launch(
				&basic.device, &basic.kernel,
				[grid_x, grid_y, 1],
				[basic.metadata.THREADS_PER_BLOCK, 1, 1],
				basic.metadata.SMEM_BYTES,
				&mut raw_args,
			)
		}
	}
}

//--------------------------------------------------------------------------------------------------
