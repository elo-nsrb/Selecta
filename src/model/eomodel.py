"""
EOModel and related neural network classes for SELECTA.
Defines multimodal and unimodal architectures for EHR and omics data, including encoders, classifiers, and fusion strategies.
"""
import torch
import torch.nn as nn


def init_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        module.bias.data.fill_(0.01)
    for _, m in module.named_modules():
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            m.bias.data.fill_(0.01)


class Classifier(nn.Module):
    """
    Simple linear classifier for feature-to-class prediction.
    """
    def __init__(self, input_size, output_size):
        super(Classifier, self).__init__()
        self.fc = nn.Linear(input_size, output_size, bias=True)
        self.fc.apply(init_weights)

    def forward(self, x):
        """
        Forward pass for classifier.
        Args:
            x (Tensor): Input features.
        Returns:
            tuple: (logits, input features)
        """
        logits = self.fc(x)
        return logits, x


class ClassifierSum(nn.Module):
    """
    Classifier that sums logits from two feature sources (e.g., EHR and omics).
    """
    def __init__(self, m1_feature_size, m2_feature_size, output_size):
        super(ClassifierSum, self).__init__()
        self.fc_m1 = nn.Linear(m1_feature_size, output_size, bias=True)
        self.fc_m1.apply(init_weights)
        self.fc_m2 = nn.Linear(m2_feature_size, output_size, bias=True)
        self.fc_m2.apply(init_weights)

    def forward(self, x1, x2):
        """
        Forward pass for summed classifier.
        Args:
            x1 (Tensor): First feature set.
            x2 (Tensor): Second feature set.
        Returns:
            tuple: (summed logits, concatenated features)
        """
        logits_m1 = self.fc_m1(x1)
        logits_m2 = self.fc_m2(x2)
        return logits_m1 + logits_m2, torch.cat([x1, x2], dim=-1)


class EhrEncoder(nn.Module):
    """
    Encoder network for EHR data.
    """
    def __init__(self, ehr_cfg):
        super(EhrEncoder, self).__init__()
        layers = ehr_cfg["layers"]
        self.layers = layers
        if len(self.layers)>0:
            fc1 = nn.Linear(ehr_cfg["input_size"], layers[0])
            fc1.apply(init_weights)
            fc2 = nn.Linear(layers[0], ehr_cfg["output_size"])
            fc2.apply(init_weights)

            self.encoder =  nn.Sequential(
                                fc1,
                                nn.BatchNorm1d(num_features=layers[0]),
                                nn.ReLU(),
                                fc2)

    def forward(self, x):
        """
        Forward pass for EHR encoder.
        Args:
            x (Tensor): Input EHR features.
        Returns:
            Tensor: Encoded features.
        """
        if len(self.layers)>0:
            return self.encoder(x)
        else:
            return x


class OmicsEncoder(nn.Module):
    """
    Encoder network for omics data.
    """
    def __init__(self, omics_cfg):
        super(OmicsEncoder, self).__init__()
        layers = omics_cfg["layers"]
        self.fc1 = nn.Linear(omics_cfg["input_size"], layers[0])
        self.fc1.apply(init_weights)
        self.fc2 = nn.Linear(layers[0], omics_cfg["output_size"])
        self.fc2.apply(init_weights)

        self.encoder =  nn.Sequential(
                            self.fc1,
                            nn.BatchNorm1d(layers[0]),
                            nn.ReLU(),
                            self.fc2)

    def forward(self, x):
        """
        Forward pass for omics encoder.
        Args:
            x (Tensor): Input omics features.
        Returns:
            Tensor: Encoded features.
        """
        return self.encoder(x)

class AlignNet(nn.Module):
    """
    Neural network for aligning EHR and omics feature spaces.
    """
    def __init__(self, align_config, m1_feature_size, m2_feature_size):
        super(AlignNet, self).__init__()
        layers = align_config["layers"]
        self.fc1 = nn.Linear(m1_feature_size, layers[0])
        self.fc1.apply(init_weights)
        self.fc2 = nn.Linear(layers[0], m2_feature_size)
        self.fc2.apply(init_weights)

        self.align_nn =  nn.Sequential(
                            self.fc1,
                            nn.BatchNorm1d(layers[0]),
                            nn.ReLU(),
                            self.fc2)
    def forward(self, x):
        """
        Forward pass for alignment network.
        Args:
            x (Tensor): Input features to align.
        Returns:
            Tensor: Aligned features.
        """
        return self.align_nn(x)

class EOModel(nn.Module):
    """
    Multimodal model for EHR and omics data fusion.
    Supports concatenation and summation fusion strategies.
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(EOModel, self).__init__()
        self.fuse = cfg_model["fuse"]
        m1_feature_size = cfg_model["ehr_model"]["output_size"]
        m2_feature_size = cfg_model["omics_model"]["output_size"]

        self.m1_model = EhrEncoder(cfg_model["ehr_model"])
        self.m2_model = OmicsEncoder(cfg_model["omics_model"])

        #self.align_layer = AlignNet(**cfg_model["align_model"])

        class_num = cfg_model["n_classes"]
        if self.fuse == "concat":
            self.mm_classifier = Classifier(m1_feature_size + m2_feature_size, class_num)
        elif self.fuse == "sum":
            self.mm_classifier = ClassifierSum(m1_feature_size, m2_feature_size, class_num)
        else:
            raise NotImplemented(self.fuse)

        self.m1_classifier = Classifier(m1_feature_size, class_num)
        self.m2_classifier = Classifier(m2_feature_size, class_num)
        ##TODO pretrained classifier

    def feature_extraction(self, m1_input, m2_input):
        """
        Extract features from EHR and omics inputs.
        """
        m1_feature = self.m1_model(m1_input)
        if m2_input is not None:
            m2_feature = self.m2_model(m2_input)
            return m1_feature, m2_feature
        else:
            return m1_feature

    def forward(self, m1_feature, m2_feature,
                        return_latent=False):
        """
        Forward pass for multimodal model.
        Args:
            m1_feature (Tensor): EHR features.
            m2_feature (Tensor): Omics features or None.
            return_latent (bool): If True, return latent features.
        Returns:
            Various logits and features depending on fusion and flags.
        """
            #pred_omics_feature = self.align_nn(m1_feature)
            #use proxy
            #if m2_feature is None:
            #    m2_features = pred_omics_feature
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        if m2_feature is None:
            if return_latent:
                return ehr_logits, ehr_feature
            else:
                return ehr_logits
        else:
            omics_logits, omics_feature = self.m2_classifier(m2_feature)

            if self.fuse == "concat":
                concat_mm_features = torch.cat([m1_feature, m2_feature], dim=-1)
                mm_logits, mm_feature = self.mm_classifier(concat_mm_features)
            elif self.fuse == "sum":
                mm_logits = (ehr_logits + omics_logits ) / 2
                mm_feature = torch.cat([m1_feature, m2_feature], dim=-1)
            elif self.fuse == "attention":
                mm_logits, mm_feature = self.mm_classifier(m1_feature, m2_feature)
            else:
                raise NotImplemented(self.fuse)

            if return_latent:
                return ehr_logits, omics_logits, mm_logits, ehr_feature, omics_feature, mm_feature#, pred_omics_feature
            else:
                return ehr_logits, omics_logits, mm_logits#, pred_omics_feature

class EhrModel(nn.Module):
    """
    Unimodal model for EHR data only.
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(EhrModel, self).__init__()
        self.fuse = cfg_model["fuse"]
        class_num = cfg_model["n_classes"]
        m1_feature_size = cfg_model["ehr_model"]["input_size"]

        self.m1_model = EhrEncoder(cfg_model["ehr_model"])

        self.m1_classifier = Classifier(cfg_model["ehr_model"]["output_size"], class_num)

    def feature_extraction(self, m1_input):
        """
        Extract features from EHR input.
        """
        m1_feature = self.m1_model(m1_input)
        return m1_feature

    def forward(self, m1_feature,
                        return_latent=False):
        """
        Forward pass for EHR-only model.
        """
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        return ehr_logits


class EOModel_OMICS(nn.Module):
    """
    Model for omics-only prediction, with EHR as auxiliary input.
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(EOModel_OMICS, self).__init__()
        self.fuse = cfg_model["fuse"]
        m1_feature_size = cfg_model["ehr_model"]["output_size"]
        m2_feature_size = cfg_model["omics_model"]["output_size"]

        self.m1_model = EhrEncoder(cfg_model["ehr_model"])
        self.m2_model = OmicsEncoder(cfg_model["omics_model"])

        class_num = cfg_model["n_classes"]
        self.m2_classifier = Classifier(m2_feature_size, class_num)
        self.m1_classifier = Classifier(m1_feature_size, class_num)
        ##TODO pretrained classifier

    def feature_extraction(self, m1_input, m2_input):
        """
        Extract features from EHR and omics inputs.
        """
        m1_feature = self.m1_model(m1_input)
        if m2_input is not None:
            m2_feature = self.m2_model(m2_input)
            return m1_feature, m2_feature
        else:
            return m1_feature
    def predict_m2(self,m2_input,
                        ):
        """
        Predict omics logits from omics input.
        """
        m2_feature = self.m2_model(m2_input)
        omics_logits, omics_feature = self.m2_classifier(m2_feature)
        return omics_logits


    def forward(self, m1_feature, m2_feature,
                        return_latent=False):
        """
        Forward pass for omics model.
        """
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        if m2_feature is None:
            if return_latent:
                return ehr_logits, ehr_feature
            else:
                return ehr_logits
        else:
            omics_logits, omics_feature = self.m2_classifier(m2_feature)

            if return_latent:
                return ehr_logits, omics_logits, ehr_feature, omics_feature#, pred_omics_feature
            else:
                return ehr_logits, omics_logits#, pred_omics_feature

class EOModel_cohort(nn.Module):
    """
    Model for cohort-based multimodal prediction (EHR + omics).
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(EOModel_cohort, self).__init__()
        m1_feature_size = cfg_model["ehr_model"]["output_size"]
        m2_feature_size = cfg_model["omics_model"]["output_size"]

        self.m1_model = EhrEncoder(cfg_model["ehr_model"])
        self.m2_model = OmicsEncoder(cfg_model["omics_model"])

        class_num = cfg_model["n_classes"]

        self.m1_classifier = Classifier(m1_feature_size, class_num)
        self.m2_classifier = Classifier(m2_feature_size, class_num)
        ##TODO pretrained classifier

    def feature_extraction(self, m1_input, m2_input):
        """
        Extract features from EHR and omics inputs.
        """
        m1_feature = self.m1_model(m1_input)
        if m2_input is not None:
            m2_feature = self.m2_model(m2_input)
            return m1_feature, m2_feature
        else:
            return m1_feature

    def forward(self, m1_feature, m2_feature,
                        return_latent=False):
        """
        Forward pass for cohort multimodal model.
        """
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        if m2_feature is None:
            if return_latent:
                return ehr_logits, ehr_feature
            else:
                return ehr_logits
        else:
            omics_logits, omics_feature = self.m2_classifier(m2_feature)

            if return_latent:
                return ehr_logits, omics_logits, ehr_feature, omics_feature#, pred_omics_feature
            else:
                return ehr_logits, omics_logits#, pred_omics_feature


class EOModel_retro(nn.Module):
    """
    Retrospective multimodal model (EHR + omics) without m2 classifier.
    Supports fusion strategies and interpretation mode.
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(EOModel_retro, self).__init__()
        """
        EO model without m2 classifier
        """
        self.fuse = cfg_model["fuse"]
        m1_feature_size = cfg_model["ehr_model"]["output_size"]
        m2_feature_size = cfg_model["omics_model"]["output_size"]

        self.m1_model = EhrEncoder(cfg_model["ehr_model"])
        self.m2_model = OmicsEncoder(cfg_model["omics_model"])

        #self.align_layer = AlignNet(**cfg_model["align_model"])

        class_num = cfg_model["n_classes"]
        if self.fuse == "concat":
            self.mm_classifier = Classifier(m1_feature_size + m2_feature_size, class_num)
        elif self.fuse == "sum":
            self.mm_classifier = ClassifierSum(m1_feature_size, m2_feature_size, class_num)
        else:
            raise NotImplemented(self.fuse)

        self.m1_classifier = Classifier(m1_feature_size, class_num)
        #self.m2_classifier = Classifier(m2_feature_size, class_num)
        ##TODO pretrained classifier
    def predict_m2(self,m2_input,
                        ):
        """
        Predict omics logits from omics input (if m2_classifier exists).
        """
        m2_feature = self.m2_model(m2_input)
        omics_logits, omics_feature = self.m2_classifier(m2_feature)
        return omics_logits

    def feature_extraction(self, m1_input, m2_input):
        """
        Extract features from EHR and omics inputs.
        """
        m1_feature = self.m1_model(m1_input)
        if m2_input is not None:
            m2_feature = self.m2_model(m2_input)
            return m1_feature, m2_feature
        else:
            return m1_feature

    def forward(self, m1_feature, m2_feature,
                        return_latent=False,
                       extract_feature=False,
               interpretation=False):
        """
        Forward pass for retrospective multimodal model.
        Args:
            m1_feature (Tensor): EHR features.
            m2_feature (Tensor): Omics features or None.
            return_latent (bool): If True, return latent features.
            extract_feature (bool): If True, extract features before forward.
            interpretation (bool): If True, return only mm_logits.
        Returns:
            Various logits and features depending on fusion and flags.
        """
        if extract_feature:
            m1_feature, m2_feature = self.feature_extraction(m1_feature, m2_feature)
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        if m2_feature is None:
            if return_latent:
                return ehr_logits, ehr_feature
            else:
                return ehr_logits
        else:
            if self.fuse == "concat":
                concat_mm_features = torch.cat([m1_feature, m2_feature], dim=-1)
                mm_logits, mm_feature = self.mm_classifier(concat_mm_features)
            elif self.fuse == "sum":
                mm_logits = (ehr_logits + omics_logits ) / 2
                mm_feature = torch.cat([m1_feature, m2_feature], dim=-1)
            elif self.fuse == "attention":
                mm_logits, mm_feature = self.mm_classifier(m1_feature, m2_feature)
            else:
                raise NotImplemented(self.fuse)

            if return_latent:
                return ehr_logits, mm_logits, ehr_feature, omics_feature, mm_feature#, pred_omics_feature
            elif interpretation:
                return mm_logits
            else:
                return ehr_logits, mm_logits#, pred_omics_feature

class OmicsModel_cohort(nn.Module):
    """
    Model for cohort-based omics prediction with EHR as auxiliary input.
    """
    def __init__(self,
            cfg_model,
            pretraining=False,
            ):
        super(OmicsModel_cohort, self).__init__()
        m1_feature_size = cfg_model["ehr_model"]["output_size"]
        m2_feature_size = cfg_model["omics_model"]["output_size"]
        self.m1_model = EhrEncoder(cfg_model["ehr_model"])
        self.m2_model = OmicsEncoder(cfg_model["omics_model"])
        class_num = cfg_model["n_classes"]
        self.m1_classifier = Classifier(m1_feature_size, class_num)
        self.m2_classifier = Classifier(m2_feature_size, class_num)

    def feature_extraction(self, m1_input, m2_input):
        """
        Extract features from EHR and omics inputs.
        """
        m1_feature = self.m1_model(m1_input)
        if m2_input is not None:
            m2_feature = self.m2_model(m2_input)
            return m1_feature, m2_feature
        else:
            return m1_feature


    def predict_m2(self,m2_input,
                        ):
        """
        Predict omics logits from omics input.
        """
        m2_feature = self.m2_model(m2_input)
        omics_logits, omics_feature = self.m2_classifier(m2_feature)
        return omics_logits

    def forward(self, m1_feature, m2_feature,
                        return_latent=False, **kwargs):
        """
        Forward pass for cohort omics model.
        """
        ehr_logits, ehr_feature = self.m1_classifier(m1_feature)
        if m2_feature is None:
            if return_latent:
                return ehr_logits, ehr_feature
            else:
                return ehr_logits
        else:
            omics_logits, omics_feature = self.m2_classifier(m2_feature)

            if return_latent:
                return ehr_logits, omics_logits, ehr_feature, omics_feature#, pred_omics_feature
            else:
                return ehr_logits, omics_logits#, pred_omics_feature
