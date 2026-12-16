//! exp / ln / cos / sin / powf / atan from the libm crate (musl's algorithms) on every target. wasm32's std calls these same functions, so the native
//! builds (phones, desktop) give the wasm modules' bits instead of the platform libm's (glibc, bionic, Apple: last-bit differences that
//! reach the argmax). sqrt is IEEE everywhere and stays std's.
pub(crate) trait Mathf: Sized {
    fn exp_(self) -> Self;
    fn ln_(self) -> Self;
    fn cos_(self) -> Self;
    fn sin_(self) -> Self;
    fn powf_(self, e: Self) -> Self;
    fn atan_(self) -> Self;
}
impl Mathf for f32 {
    #[inline(always)] fn exp_(self) -> f32 { libm::expf(self) }
    #[inline(always)] fn ln_(self) -> f32 { libm::logf(self) }
    #[inline(always)] fn cos_(self) -> f32 { libm::cosf(self) }
    #[inline(always)] fn sin_(self) -> f32 { libm::sinf(self) }
    #[inline(always)] fn powf_(self, e: f32) -> f32 { libm::powf(self, e) }
    #[inline(always)] fn atan_(self) -> f32 { libm::atanf(self) }
}
impl Mathf for f64 {
    #[inline(always)] fn exp_(self) -> f64 { libm::exp(self) }
    #[inline(always)] fn ln_(self) -> f64 { libm::log(self) }
    #[inline(always)] fn cos_(self) -> f64 { libm::cos(self) }
    #[inline(always)] fn sin_(self) -> f64 { libm::sin(self) }
    #[inline(always)] fn powf_(self, e: f64) -> f64 { libm::pow(self, e) }
    #[inline(always)] fn atan_(self) -> f64 { libm::atan(self) }
}
