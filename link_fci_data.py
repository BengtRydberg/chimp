"""
CLI tool to symlink FCI NetCDF files for a specific date range into a CHIMP
training or validation directory.
"""
import datetime as dt
import os
from pathlib import Path
import click

FILE_FMT = "fci_%Y%m%d_%H_%M.nc"


@click.command()
@click.option(
    "--source-dir",
    default="/data/lang/satellit2/geo/0deg/chimp_reprocessing/chimp_nordic/lvl1c/fci/meps/2kms",
    show_default=True,
    type=click.Path(exists=True, file_okay=False, path_type=Path),
    help="Base directory containing YYYY/MM/DD subdirectories with FCI files.",
)
@click.option(
    "--dest-dir",
    default=lambda: os.path.expandvars("${TMPDIR}/training_data/fci"),
    show_default="${TMPDIR}/training_data/fci",
    type=click.Path(file_okay=False, path_type=Path),
    help="Destination directory for the symlinks.",
)
@click.option(
    "--start",
    "start_date",
    required=True,
    type=click.DateTime(formats=["%Y-%m-%d", "%Y%m%d"]),
    help="Start date (inclusive), e.g. 2025-03-15 or 20250315.",
)
@click.option(
    "--end",
    "end_date",
    required=True,
    type=click.DateTime(formats=["%Y-%m-%d", "%Y%m%d"]),
    help="End date (inclusive), e.g. 2025-03-16 or 20250316.",
)
def link_fci(source_dir: Path, dest_dir: Path, start_date: dt.datetime, end_date: dt.datetime):
    """Symlink FCI files between START and END dates."""
    if end_date < start_date:
        raise click.BadParameter("End date must be on or after start date.")

    dest_dir.mkdir(parents=True, exist_ok=True)
    linked_count = 0

    curr_date = start_date.date()
    last_date = end_date.date()

    while curr_date <= last_date:
        day_dir = source_dir / f"{curr_date.year:04d}" / f"{curr_date.month:02d}" / f"{curr_date.day:02d}"
        if day_dir.is_dir():
            for source_file in sorted(day_dir.glob("fci_*.nc")):
                dest_file = dest_dir / source_file.name
                if dest_file.exists() or dest_file.is_symlink():
                    dest_file.unlink()
                os.symlink(source_file.resolve(), dest_file)
                linked_count += 1
        else:
            click.echo(f"Warning: Directory not found: {day_dir}", err=True)

        curr_date += dt.timedelta(days=1)

    click.echo(f"Done! Linked {linked_count} FCI files to {dest_dir}")


if __name__ == "__main__":
    link_fci()
