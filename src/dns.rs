//! Reading the NSID option out of a DNS reply (RFC 5001), as RIPE Atlas stores it in `abuf`.

/// Option code of NSID in the EDNS OPT record.
const NSID_OPTION: u16 = 3;
/// Record type of the EDNS OPT pseudo-record.
const TYPE_OPT: u16 = 41;

/// The NSID of a DNS message, if the reply carries one.
///
/// # Arguments
/// * `message` - A DNS message in wire format (the decoded `abuf`).
pub fn nsid(message: &[u8]) -> Option<Vec<u8>> {
    let count = |at: usize| {
        Some(u16::from_be_bytes([
            *message.get(at)?,
            *message.get(at + 1)?,
        ]))
    };
    let questions = count(4)?;
    let records = [count(6)?, count(8)?, count(10)?]
        .into_iter()
        .map(usize::from)
        .sum::<usize>();

    let mut pos = 12;
    for _ in 0..questions {
        pos = skip_name(message, pos)? + 4; // type and class
    }
    for _ in 0..records {
        pos = skip_name(message, pos)?;
        let kind = count(pos)?;
        let rdlength = usize::from(count(pos + 8)?);
        let rdata = message.get(pos + 10..pos + 10 + rdlength)?;
        if kind == TYPE_OPT {
            if let Some(found) = nsid_option(rdata) {
                return Some(found);
            }
        }
        pos += 10 + rdlength;
    }
    None
}

/// The NSID in the options of an OPT record.
fn nsid_option(mut options: &[u8]) -> Option<Vec<u8>> {
    while options.len() >= 4 {
        let code = u16::from_be_bytes([options[0], options[1]]);
        let length = usize::from(u16::from_be_bytes([options[2], options[3]]));
        let data = options.get(4..4 + length)?;
        if code == NSID_OPTION {
            return Some(data.to_vec());
        }
        options = &options[4 + length..];
    }
    None
}

/// The position after the (possibly compressed) name at `pos`.
fn skip_name(message: &[u8], mut pos: usize) -> Option<usize> {
    loop {
        let length = *message.get(pos)?;
        match length {
            0 => return Some(pos + 1),
            // A compression pointer ends the name
            l if l & 0xC0 == 0xC0 => return Some(pos + 2),
            l => pos += 1 + usize::from(l),
        }
    }
}
