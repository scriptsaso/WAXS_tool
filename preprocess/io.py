import numpy as np
import io


def load_linecut(file):
    """
    Streamlit UploadedFile için,
    np.loadtxt(path) ile birebir davranış.
    """
    # UploadedFile -> string buffer
    text = file.getvalue().decode("utf-8")
    buffer = io.StringIO(text)

    data = np.loadtxt(buffer)

    if data.ndim != 2 or data.shape[1] < 2:
        raise ValueError(
            "Linecut file must have at least two columns (x, intensity)."
        )

    x = data[:, 0]
    y = data[:, 1]
    return x, y

def load_triplet_batch(sample_files, solvent_files, glass_files):
    """
    Load sample / solvent / glass linecuts as indexed triplets.

    Parameters
    ----------
    sample_files : list
    solvent_files : list
    glass_files : list

    Returns
    -------
    batch : list of dict
        Each element corresponds to ONE dataset:
        {
            "x": x,
            "y_sample": ys,
            "y_solvent": y_solvent,
            "y_glass": y_glass,
            "label": filename
        }
    """
    if not (
        len(sample_files)
        == len(solvent_files)
        == len(glass_files)
    ):
        raise ValueError(
            "Sample, solvent, and glass file counts must match."
        )

    batch = []

    for i in range(len(sample_files)):
        x, ys = load_linecut(sample_files[i])
        _, y_solvent = load_linecut(solvent_files[i])
        _, y_glass = load_linecut(glass_files[i])

        label = getattr(sample_files[i], "name", f"dataset_{i}")

        batch.append(
            {
                "x": x,
                "y_sample": ys,
                "y_solvent": y_solvent,
                "y_glass": y_glass,
                "label": label,
            }
        )

    return batch
