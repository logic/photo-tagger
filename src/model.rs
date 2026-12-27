//! Runs the RAM++ model on one picture and turns its scores into tags.

use std::io::Cursor;
use std::path::Path;

use anyhow::{Context, Result, bail};
use image::imageops::FilterType;
use image::{DynamicImage, ImageDecoder, ImageReader, Limits};
use ort::session::Session;
use ort::value::Tensor;

/// The model takes pictures of this size, whatever their shape was.
const SIDE: u32 = 384;
const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];
/// Enough for a 50-megapixel picture, so that a small file that unpacks to
/// a huge one can't use up the memory.
const MAX_DECODED_BYTES: u64 = 256 * 1024 * 1024;

/// One tag the model knows, with the score a picture needs to get it.
#[derive(Debug, PartialEq)]
struct Label {
    name: String,
    threshold: f32,
}

pub struct Tagger {
    session: Session,
    labels: Vec<Label>,
}

impl Tagger {
    /// Loads `ram.onnx` and `labels.tsv` from `dir`.
    pub fn load(dir: &Path, threads: usize) -> Result<Self> {
        let labels_path = dir.join("labels.tsv");
        let labels = std::fs::read_to_string(&labels_path)
            .with_context(|| format!("reading {}", labels_path.display()))?;
        let labels = parse_labels(&labels)?;
        let model = dir.join("ram.onnx");
        let runtime = ort::init().with_telemetry(false).build()?;
        let session = Session::builder(&runtime)
            .and_then(|b| Ok(b.with_intra_threads(threads)?))
            .and_then(|mut b| b.commit_from_file(&model))
            .with_context(|| format!("loading {}", model.display()))?;
        Ok(Self { session, labels })
    }

    /// The picture's tags, most certain first, without those in `ignore`.
    pub fn tag(&mut self, pixels: Vec<f32>, ignore: &[String], max: usize) -> Result<Vec<String>> {
        let side = i64::from(SIDE);
        let input = Tensor::from_array(([1, 3, side, side], pixels))?;
        let output = self.session.run(ort::inputs!["image" => input])?;
        let (_, scores) = output["scores"].try_extract_tensor::<f32>()?;
        pick(&self.labels, scores, ignore, max)
    }
}

/// Tag, threshold: one per line, separated by a tab.
fn parse_labels(text: &str) -> Result<Vec<Label>> {
    text.lines()
        .enumerate()
        .map(|(i, line)| {
            let (name, threshold) = line
                .split_once('\t')
                .with_context(|| format!("labels line {}: no tab", i + 1))?;
            Ok(Label {
                name: name.to_owned(),
                threshold: threshold
                    .parse()
                    .with_context(|| format!("labels line {}: bad threshold", i + 1))?,
            })
        })
        .collect()
}

fn pick(labels: &[Label], scores: &[f32], ignore: &[String], max: usize) -> Result<Vec<String>> {
    if labels.len() != scores.len() {
        bail!(
            "the model gives {} scores, but there are {} labels",
            scores.len(),
            labels.len()
        );
    }
    let mut found: Vec<_> = labels
        .iter()
        .zip(scores)
        .filter(|(label, score)| **score > label.threshold && !ignore.contains(&label.name))
        .collect();
    found.sort_by(|a, b| b.1.total_cmp(a.1));
    found.truncate(max);
    Ok(found.into_iter().map(|(l, _)| l.name.clone()).collect())
}

/// Decodes a picture the right way up and prepares it for the model.
pub fn prepare(bytes: &[u8]) -> Result<Vec<f32>> {
    let mut reader = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_alloc = Some(MAX_DECODED_BYTES);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let orientation = decoder.orientation()?;
    let mut picture = DynamicImage::from_decoder(decoder)?;
    picture.apply_orientation(orientation);

    let small = image::imageops::resize(&picture.to_rgb8(), SIDE, SIDE, FilterType::Triangle);
    let mut pixels = Vec::with_capacity((SIDE * SIDE * 3) as usize);
    for channel in 0..3 {
        pixels.extend(
            small
                .pixels()
                .map(|p| (f32::from(p[channel]) / 255.0 - MEAN[channel]) / STD[channel]),
        );
    }
    Ok(pixels)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn labels() -> Vec<Label> {
        parse_labels("car\t0.5\nrace car\t0.7\nstand\t0.6").unwrap()
    }

    #[test]
    fn picks_tags_above_their_own_threshold_most_certain_first() {
        let tags = pick(&labels(), &[0.6, 0.9, 0.55], &[], 10).unwrap();
        assert_eq!(tags, ["race car", "car"]);
    }

    #[test]
    fn leaves_out_ignored_tags_and_stops_at_the_maximum() {
        let ignore = ["race car".to_owned()];
        let tags = pick(&labels(), &[0.6, 0.9, 0.95], &ignore, 1).unwrap();
        assert_eq!(tags, ["stand"]);
    }

    #[test]
    fn refuses_scores_that_do_not_fit_the_labels() {
        assert!(pick(&labels(), &[0.6], &[], 10).is_err());
    }

    #[test]
    fn refuses_a_broken_labels_file() {
        assert!(parse_labels("car 0.5").is_err());
        assert!(parse_labels("car\tmany").is_err());
    }

    #[test]
    fn prepares_a_picture_channel_by_channel() {
        let mut png = Vec::new();
        image::RgbImage::from_pixel(8, 4, image::Rgb([255, 0, 0]))
            .write_to(&mut Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let pixels = prepare(&png).unwrap();
        let plane = (SIDE * SIDE) as usize;
        assert_eq!(pixels.len(), 3 * plane);
        assert!((pixels[0] - (1.0 - MEAN[0]) / STD[0]).abs() < 1e-5);
        assert!((pixels[plane] + MEAN[1] / STD[1]).abs() < 1e-5);
    }

    #[test]
    fn refuses_something_that_is_no_picture() {
        assert!(prepare(b"not a picture").is_err());
    }
}
