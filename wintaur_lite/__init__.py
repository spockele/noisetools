from configobj import ConfigObj, flatten_errors, get_extra_values
from configobj.validate import Validator, ValidateError, VdtMissingValue
import warnings
import os


class WinTAurCase(ConfigObj):
    def __init__(self, project_path: str | os.PathLike, case_name: str | os.PathLike):
        case_path: str = os.path.join(project_path, case_name + '.aurlite')
        configspec_path = os.path.abspath(os.path.join('wintaur_lite', 'configspec.aurlite'))
        configspec = ConfigObj(configspec_path, interpolation=False, list_values=False, _inspec=True)

        validator = Validator()
        super().__init__(case_path, configspec=configspec)

        validation = self.validate(validator, preserve_errors=True)
        for section, key, error in flatten_errors(self, validation):
            if issubclass(type(error), Exception):
                msg = error.args[0]
                msg = f"Section {section}, entry '{key}': " + msg

                error.args = (msg, )
                raise error

            elif isinstance(error, bool):
                raise VdtMissingValue(f"Section {section}, entry '{key}': no value provided.")

        obs_present = False
        extra_warn = []

        extra_values = get_extra_values(self, )
        for section, key in extra_values:
            if 'observers' in section:
                obs_present = True
            else:
                extra_warn.append(f"Section {list(section)}, entry '{key}': this entry is not used by WinTAur.")

        if not obs_present:
            raise VdtMissingValue(f"Section ['observers']: no observers defined.")

        for warn_msg in extra_warn:
            warnings.warn(warn_msg, category=UserWarning, stacklevel=2)


if __name__ == '__main__':
    pass
