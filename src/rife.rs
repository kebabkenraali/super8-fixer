//! RIFE frame interpolation (models\rife_v425lite.onnx) on ONNX Runtime: the frame between two
//! film frames, used to raise the output rate without repeating frames.

use anyhow::Result;
use ort::value::Tensor;

use crate::model;

pub const RIFE_FILE: &str = "rife_v425lite.onnx";

pub struct Rife {
    session: ort::session::Session,
}

impl Rife {
    /// Loads the interpolation model. None when the file is not installed.
    pub fn load(gpu: bool) -> Result<Option<Rife>> {
        let p = model::model_path(RIFE_FILE);
        if !p.is_file() {
            return Ok(None);
        }
        crate::log(&format!("Frame interpolation model: {RIFE_FILE}"));
        Ok(Some(Rife { session: model::create_session(&p, gpu)? }))
    }

    /// The frame between `a` and `b` at `t` (0 = `a`, 1 = `b`), `w` x `h` RGB like the inputs.
    pub fn between(&mut self, a: &[u8], b: &[u8], w: usize, h: usize, t: f32) -> Result<Vec<u8>> {
        // RIFE halves the picture four times: the size must be a multiple of 32
        let (pw, ph) = (w.div_ceil(32) * 32, h.div_ceil(32) * 32);
        let plane = pw * ph;
        let mut x0 = vec![0f32; 3 * plane];
        let mut x1 = vec![0f32; 3 * plane];
        for y in 0..ph {
            let sy = y.min(h - 1);
            for x in 0..pw {
                let sx = x.min(w - 1);
                let i = (sy * w + sx) * 3;
                for c in 0..3 {
                    let j = c * plane + y * pw + x;
                    x0[j] = a[i + c] as f32 / 255.0;
                    x1[j] = b[i + c] as f32 / 255.0;
                }
            }
        }
        let img0 = Tensor::from_array(([1usize, 3, ph, pw], x0))?;
        let img1 = Tensor::from_array(([1usize, 3, ph, pw], x1))?;
        let timestep = Tensor::from_array(([1usize, 1, 1, 1], vec![t.clamp(0.0, 1.0)]))?;
        let res = self.session.run(ort::inputs!["img0" => img0, "img1" => img1, "timestep" => timestep])?;
        let (_, out) = res[0].try_extract_tensor::<f32>()?;
        let mut img = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                for c in 0..3 {
                    img[(y * w + x) * 3 + c] = (out[c * plane + y * pw + x].clamp(0.0, 1.0) * 255.0).round() as u8;
                }
            }
        }
        Ok(img)
    }
}
