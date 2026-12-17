//! Regev's LWE encryption, one bit at a time.
//!
//! The public key is `m` noisy linear equations in the secret: `A` uniform over
//! `Z_q`, `s` the secret, `e` small, and `b = As + e`. Recovering `s` from `(A, b)`
//! is learning with errors, which is as hard as the lattice problems behind it.
//!
//! A bit rides on a random subset of those equations. With `r` in `{0, 1}^m`,
//! `u = A^T r` and `v = <b, r> + bit * q/2`, and since `<b, r> = <u, s> + <e, r>`,
//! whoever holds `s` sees `v - <u, s> = <e, r> + bit * q/2`. The errors add up but
//! stay small, so rounding to the nearer of `0` and `q/2` gives the bit back, as long
//! as `|<e, r>| < q/4`.
//!
//! Regev, "On lattices, learning with errors, random linear codes, and
//! cryptography", STOC 2005. Run with `cargo run --release --bin lwe`.

use num_bigint::BigInt;
use rand::RngExt;
use ruffini::integers::Integers;
use ruffini::matrices::Matrix;
use ruffini::structures::{Domain, QuotientRing, QuotientRingElement};
use std::sync::Arc;

type Field = Arc<QuotientRing<Integers>>;
type Element = QuotientRingElement<Integers>;
/// A column vector, which is a matrix of one column.
type Vector = Matrix<Field>;

const MODULUS: i64 = 3329;
/// How many coordinates the secret has.
const SECRET: usize = 8;
/// How many noisy equations the public key gives away.
const SAMPLES: usize = 32;
/// Errors are drawn from `-ERROR..=ERROR`.
const ERROR: i64 = 4;

/// `A` and `b = As + e`: the equations the secret satisfies but for the errors.
struct PublicKey {
    a: Matrix<Field>,
    b: Vector,
}

/// `u = A^T r` and `v = <b, r> + bit * q/2`.
struct Ciphertext {
    u: Vector,
    v: Element,
}

/// A matrix of uniform entries.
fn uniform(field: &Field, rows: usize, cols: usize, rng: &mut impl RngExt) -> Matrix<Field> {
    Matrix::from_fn(field.clone(), rows, cols, |_, _| {
        field.element(rng.random_range(0..MODULUS))
    })
}

/// A column of errors, small enough that `m` of them still add up to less than `q/4`.
fn errors(field: &Field, rows: usize, rng: &mut impl RngExt) -> Vector {
    Matrix::from_fn(field.clone(), rows, 1, |_, _| {
        field.element(rng.random_range(-ERROR..=ERROR))
    })
}

/// A column of zeros and ones, which is the subset of the equations to add up.
fn subset(field: &Field, rows: usize, rng: &mut impl RngExt) -> Vector {
    Matrix::from_fn(field.clone(), rows, 1, |_, _| {
        field.element(rng.random_range(0..2))
    })
}

/// The entry of a one by one matrix, which is what an inner product comes back as.
fn only(product: Matrix<Field>) -> Element {
    product.get(0, 0).clone()
}

/// The representative in `-q/2..=q/2`, which is what rounding to the nearer of `0`
/// and `q/2` needs: the library reduces representatives without centring them.
fn centred(x: &Element) -> i64 {
    let value: BigInt = x.representative().clone().into();
    let reduced = i64::try_from(((value % MODULUS) + MODULUS) % MODULUS).expect("below q");
    if reduced > MODULUS / 2 {
        reduced - MODULUS
    } else {
        reduced
    }
}

/// A public key and the secret it hides.
fn keys(field: &Field, rng: &mut impl RngExt) -> (PublicKey, Vector) {
    let a = uniform(field, SAMPLES, SECRET, rng);
    let s = uniform(field, SECRET, 1, rng);
    let b = a.clone() * s.clone() + errors(field, SAMPLES, rng);
    (PublicKey { a, b }, s)
}

fn encrypt(key: &PublicKey, bit: bool, rng: &mut impl RngExt) -> Ciphertext {
    let field = key.a.base().clone();
    let r = subset(&field, SAMPLES, rng);
    Ciphertext {
        u: key.a.transpose() * r.clone(),
        v: only(key.b.transpose() * r) + field.element(if bit { MODULUS / 2 } else { 0 }),
    }
}

/// What the holder of `s` sees: `<e, r> + bit * q/2`, which is near `0` or near
/// `q/2`.
fn unmask(secret: &Vector, ciphertext: &Ciphertext) -> Element {
    ciphertext.v.clone() - only(secret.transpose() * ciphertext.u.clone())
}

fn decrypt(secret: &Vector, ciphertext: &Ciphertext) -> bool {
    centred(&unmask(secret, ciphertext)).abs() > MODULUS / 4
}

/// How far what the secret sees lies from the nearer of `0` and `q/2`, which is the
/// `<e, r>` that the errors added up to.
fn noise(secret: &Vector, ciphertext: &Ciphertext, bit: bool) -> i64 {
    let seen = centred(&unmask(secret, ciphertext));
    if bit {
        seen.abs() - MODULUS / 2
    } else {
        seen
    }
}

fn main() {
    let mut rng = rand::rng();
    let field = Integers::modulo(MODULUS);

    println!("Regev's LWE, one bit at a time\n");
    println!("1. The parameters");
    println!("   q = {MODULUS}, {SECRET} secret coordinates, {SAMPLES} equations, errors in -{ERROR}..={ERROR}");
    println!(
        "   rounding needs |<e, r>| < q/4 = {}, and {SAMPLES} errors reach {} at worst",
        MODULUS / 4,
        SAMPLES as i64 * ERROR
    );

    println!("\n2. A key");
    let (public, secret) = keys(&field, &mut rng);
    println!(
        "   A is {} by {}, and b = As + e is {} by {}",
        public.a.rows(),
        public.a.cols(),
        public.b.rows(),
        public.b.cols()
    );

    println!("\n3. A bit");
    for bit in [false, true] {
        let ciphertext = encrypt(&public, bit, &mut rng);
        let seen = if bit { "q/2 + " } else { "" };
        println!(
            "   {} encrypts to v - <u, s> = {seen}{}, which rounds to {}",
            u8::from(bit),
            noise(&secret, &ciphertext, bit),
            u8::from(decrypt(&secret, &ciphertext))
        );
    }

    println!("\n4. A message");
    let message = "Hi";
    let sent: Vec<Ciphertext> = message
        .bytes()
        .flat_map(|byte| (0..8).map(move |i| byte >> i & 1 == 1))
        .map(|bit| encrypt(&public, bit, &mut rng))
        .collect();
    let received: String = sent
        .chunks(8)
        .map(|byte| {
            let bits = byte
                .iter()
                .enumerate()
                .fold(0u8, |acc, (i, c)| acc | u8::from(decrypt(&secret, c)) << i);
            char::from(bits)
        })
        .collect();
    println!(
        "   {message:?} went out as {} ciphertexts and came back as {received:?}",
        sent.len()
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bit_survives_the_round_trip() {
        let mut rng = rand::rng();
        let field = Integers::modulo(MODULUS);
        let (public, secret) = keys(&field, &mut rng);
        for bit in [false, true] {
            for _ in 0..200 {
                let ciphertext = encrypt(&public, bit, &mut rng);
                assert_eq!(decrypt(&secret, &ciphertext), bit);
            }
        }
    }

    #[test]
    fn the_errors_stay_inside_the_budget() {
        // Which is why the round trip works: what the secret sees is q/2 for a one,
        // give or take an accumulated error of less than q/4.
        let mut rng = rand::rng();
        let field = Integers::modulo(MODULUS);
        let (public, secret) = keys(&field, &mut rng);
        for bit in [false, true] {
            for _ in 0..200 {
                let ciphertext = encrypt(&public, bit, &mut rng);
                let error = noise(&secret, &ciphertext, bit);
                assert!(
                    error.abs() < MODULUS / 4,
                    "an error of {error} past the budget of {}",
                    MODULUS / 4
                );
                assert!(
                    error.abs() <= SAMPLES as i64 * ERROR,
                    "{error} is not small"
                );
            }
        }
    }

    #[test]
    fn the_same_bit_encrypts_differently_each_time() {
        let mut rng = rand::rng();
        let field = Integers::modulo(MODULUS);
        let (public, secret) = keys(&field, &mut rng);
        let (first, second) = (
            encrypt(&public, true, &mut rng),
            encrypt(&public, true, &mut rng),
        );
        assert_ne!(first.u, second.u, "the mask repeated");
        assert_eq!(decrypt(&secret, &first), decrypt(&secret, &second));
    }
}
